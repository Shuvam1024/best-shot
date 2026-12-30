"""Non-destructive XMP sidecars for Lightroom, darktable and friends.

Writes xmp:Rating, xmp:Label, dc:subject keywords, lr:hierarchicalSubject and
darktable:colorlabels, plus best-shot's own scores in a private namespace. Existing
sidecars are merged rather than replaced: foreign properties and the photographer's own
keywords survive, earlier best-shot tags (and those written under the
old burstpick name) are swapped out (so re-culling is idempotent),
the previous file is copied to *.xmp.bak first, and every write is atomic.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "lr": "http://ns.adobe.com/lightroom/1.0/",
    "darktable": "http://darktable.sf.net/",
    "bestshot": "https://github.com/Shuvam1024/best-shot/ns/1.0/",
}
# Sidecars written before the rename used this namespace and tag prefix; they are read
# and migrated on the next write.
LEGACY_NS = "https://github.com/Shuvam1024/burstpick/ns/1.0/"
for _prefix, _uri in NS.items():
    ET.register_namespace(_prefix, _uri)

TAG_PREFIX = "best-shot:"
HIER_PREFIX = "best-shot|"
LEGACY_TAG_PREFIX = "burstpick:"
LEGACY_HIER_PREFIX = "burstpick|"
# darktable colour label ids
DT_COLORS = {"Red": 0, "Yellow": 1, "Green": 2, "Blue": 3, "Purple": 4}
SidecarStyle = Literal["darktable", "lightroom"]
_XPACKET_BEGIN = '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
_XPACKET_END = '\n<?xpacket end="w"?>\n'


def _q(prefix: str, name: str) -> str:
    return f"{{{NS[prefix]}}}{name}"


@dataclass
class XmpUpdate:
    rating: int | None = None
    label: str | None = None
    tags: list[str] = field(default_factory=list)
    fields: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rating is not None and not -1 <= self.rating <= 5:
            raise ValueError("xmp:Rating must be in -1..5")


@dataclass(frozen=True)
class XmpData:
    rating: int | None
    label: str | None
    subjects: tuple[str, ...]
    fields: Mapping[str, str]


@dataclass(frozen=True)
class SidecarResult:
    image: Path
    sidecar: Path
    action: Literal["create", "update", "unchanged"]
    backup: Path | None = None


def sidecar_path(image: Path, style: SidecarStyle = "darktable") -> Path:
    """darktable/digiKam: IMG_1.jpg.xmp; Lightroom: IMG_1.xmp."""
    image = Path(image)
    if style == "lightroom":
        return image.with_suffix(".xmp")
    return image.with_name(image.name + ".xmp")


def _empty_document() -> ET.Element:
    root = ET.Element(_q("x", "xmpmeta"), {_q("x", "xmptk"): "best-shot"})
    rdf = ET.SubElement(root, _q("rdf", "RDF"))
    ET.SubElement(rdf, _q("rdf", "Description"), {_q("rdf", "about"): ""})
    return root


def _description(root: ET.Element) -> ET.Element:
    rdf = root.find(_q("rdf", "RDF")) if root.tag != _q("rdf", "RDF") else root
    if rdf is None:
        rdf = ET.SubElement(root, _q("rdf", "RDF"))
    desc = rdf.find(_q("rdf", "Description"))
    if desc is None:
        desc = ET.SubElement(rdf, _q("rdf", "Description"), {_q("rdf", "about"): ""})
    return desc


def _set_simple(desc: ET.Element, prefix: str, name: str, value: str) -> None:
    child = desc.find(_q(prefix, name))
    if child is not None:  # property stored as an element, keep that form
        child.text = value
    else:
        desc.set(_q(prefix, name), value)


def _get_simple(desc: ET.Element, prefix: str, name: str) -> str | None:
    child = desc.find(_q(prefix, name))
    if child is not None:
        return child.text
    return desc.get(_q(prefix, name))


def _container(desc: ET.Element, prefix: str, name: str, kind: str) -> ET.Element:
    prop = desc.find(_q(prefix, name))
    if prop is None:
        prop = ET.SubElement(desc, _q(prefix, name))
    box = prop.find(_q("rdf", kind))
    if box is None:
        box = ET.SubElement(prop, _q("rdf", kind))
    return box


def _replace_items(
    box: ET.Element, keep: Iterable[str], drop_prefix: str | tuple[str, ...], add: Sequence[str]
) -> None:
    existing = [li.text or "" for li in box.findall(_q("rdf", "li"))]
    kept = [t for t in existing if not t.startswith(drop_prefix)]
    for li in list(box):
        box.remove(li)
    for text in [*kept, *[a for a in add if a not in kept]]:
        ET.SubElement(box, _q("rdf", "li")).text = text


def apply_update(root: ET.Element, update: XmpUpdate) -> None:
    desc = _description(root)
    if update.rating is not None:
        _set_simple(desc, "xmp", "Rating", str(update.rating))
    if update.label is not None:
        _set_simple(desc, "xmp", "Label", update.label)
        colors = _container(desc, "darktable", "colorlabels", "Seq")
        existing = [li.text for li in colors.findall(_q("rdf", "li"))]
        ours = {str(DT_COLORS[c]) for c in ("Red", "Yellow", "Green")}
        user = [t for t in existing if t and t not in ours]
        for li in list(colors):
            colors.remove(li)
        for t in [*user, str(DT_COLORS.get(update.label, 0))]:
            ET.SubElement(colors, _q("rdf", "li")).text = t
    tags = [t if t.startswith(TAG_PREFIX) else TAG_PREFIX + t for t in update.tags]
    _replace_items(
        _container(desc, "dc", "subject", "Bag"), [], (TAG_PREFIX, LEGACY_TAG_PREFIX), tags
    )
    hier = [HIER_PREFIX + t[len(TAG_PREFIX) :] for t in tags]
    _replace_items(
        _container(desc, "lr", "hierarchicalSubject", "Bag"),
        [],
        (HIER_PREFIX, LEGACY_HIER_PREFIX),
        hier,
    )
    for key in [k for k in desc.attrib if k.startswith("{" + LEGACY_NS)]:
        del desc.attrib[key]
    for key, value in update.fields.items():
        desc.set(_q("bestshot", key), value)


def serialize(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return _XPACKET_BEGIN + ET.tostring(root, encoding="unicode") + _XPACKET_END


def parse(text: str) -> ET.Element:
    """Parse sidecar XML (xpacket processing instructions are dropped by the parser)."""
    root = ET.fromstring(text.lstrip("\ufeff").strip())
    if root.tag not in (_q("x", "xmpmeta"), _q("rdf", "RDF")):
        raise ValueError(f"not an XMP packet (root element {root.tag})")
    if root.tag == _q("rdf", "RDF"):
        wrapper = ET.Element(_q("x", "xmpmeta"))
        wrapper.append(root)
        root = wrapper
    return root


def render(update: XmpUpdate, existing: str | None = None) -> str:
    root = parse(existing) if existing else _empty_document()
    apply_update(root, update)
    return serialize(root)


def read_xmp(path: Path) -> XmpData:
    root = parse(Path(path).read_text(encoding="utf-8"))
    desc = _description(root)
    rating = _get_simple(desc, "xmp", "Rating")
    subj = desc.find(_q("dc", "subject"))
    subjects = tuple(li.text or "" for li in subj.iter(_q("rdf", "li"))) if subj is not None else ()
    fields = {}
    for ns in (LEGACY_NS, NS["bestshot"]):  # current namespace wins over the legacy one
        fields.update(
            {k.split("}", 1)[1]: v for k, v in desc.attrib.items() if k.startswith("{" + ns)}
        )
    return XmpData(
        rating=int(float(rating)) if rating not in (None, "") else None,
        label=_get_simple(desc, "xmp", "Label"),
        subjects=subjects,
        fields=fields,
    )


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".best-shot-", suffix=".xmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def write_sidecar(
    image: Path,
    update: XmpUpdate,
    style: SidecarStyle = "darktable",
    dry_run: bool = False,
    backup: bool = True,
) -> SidecarResult:
    """Create or merge one sidecar. Never opens the image itself for writing."""
    image = Path(image)
    target = sidecar_path(image, style)
    existing = target.read_text(encoding="utf-8") if target.exists() else None
    text = render(update, existing)
    if existing is not None and existing == text:
        return SidecarResult(image, target, "unchanged")
    action: Literal["create", "update"] = "update" if existing is not None else "create"
    if dry_run:
        return SidecarResult(image, target, action)
    bak: Path | None = None
    if existing is not None and backup:
        bak = target.with_name(target.name + ".bak")
        shutil.copy2(target, bak)
    _atomic_write(target, text)
    return SidecarResult(image, target, action, bak)
