from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from best_shot import xmp

FOREIGN = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:xmp="http://ns.adobe.com/xap/1.0/"
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
    crs:Exposure2012="+0.35">
   <xmp:Rating>2</xmp:Rating>
   <dc:subject><rdf:Bag><rdf:li>family</rdf:li><rdf:li>burstpick:reject</rdf:li></rdf:Bag></dc:subject>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""


def test_sidecar_naming(tmp_path: Path) -> None:
    img = tmp_path / "IMG_0001.JPG"
    assert xmp.sidecar_path(img, "darktable").name == "IMG_0001.JPG.xmp"
    assert xmp.sidecar_path(img, "lightroom").name == "IMG_0001.xmp"


def test_new_sidecar_is_valid_rdf_with_all_fields() -> None:
    text = xmp.render(
        xmp.XmpUpdate(rating=5, label="Green", tags=["hero", "burst-03"], fields={"Score": "0.91"})
    )
    assert text.startswith("<?xpacket begin=") and text.rstrip().endswith('<?xpacket end="w"?>')
    root = ET.fromstring(text.split("?>", 1)[1].rsplit("<?xpacket", 1)[0])
    desc = root.find(f"{{{xmp.NS['rdf']}}}RDF/{{{xmp.NS['rdf']}}}Description")
    assert desc is not None
    assert desc.get(f"{{{xmp.NS['xmp']}}}Rating") == "5"
    assert desc.get(f"{{{xmp.NS['xmp']}}}Label") == "Green"
    subjects = [li.text for li in desc.iter(f"{{{xmp.NS['rdf']}}}li")]
    assert "best-shot:hero" in subjects and "best-shot|burst-03" in subjects
    assert "2" in subjects  # darktable green colour label


def test_merge_preserves_foreign_content_and_user_keywords() -> None:
    merged = xmp.render(xmp.XmpUpdate(rating=4, label="Green", tags=["pick"]), FOREIGN)
    root = xmp.parse(merged)
    desc = root.find(f".//{{{xmp.NS['rdf']}}}Description")
    assert desc is not None
    assert desc.get("{http://ns.adobe.com/camera-raw-settings/1.0/}Exposure2012") == "+0.35"
    rating_el = desc.find(f"{{{xmp.NS['xmp']}}}Rating")
    assert rating_el is not None and rating_el.text == "4"  # element form kept, not duplicated
    assert desc.get(f"{{{xmp.NS['xmp']}}}Rating") is None
    subj = desc.find(f"{{{xmp.NS['dc']}}}subject")
    assert subj is not None
    items = [li.text for li in subj.iter(f"{{{xmp.NS['rdf']}}}li")]
    assert items == ["family", "best-shot:pick"]  # legacy burstpick tag replaced, user tag kept


def test_rerender_is_idempotent() -> None:
    upd = xmp.XmpUpdate(rating=3, label="Yellow", tags=["maybe"])
    once = xmp.render(upd)
    assert xmp.render(upd, once) == once


def test_user_blue_label_survives() -> None:
    first = xmp.render(xmp.XmpUpdate(label="Red"))
    root = xmp.parse(first)
    seq = root.find(f".//{{{xmp.NS['darktable']}}}colorlabels/{{{xmp.NS['rdf']}}}Seq")
    assert seq is not None
    ET.SubElement(seq, f"{{{xmp.NS['rdf']}}}li").text = "3"
    second = xmp.render(xmp.XmpUpdate(label="Green"), xmp.serialize(root))
    seq2 = xmp.parse(second).find(f".//{{{xmp.NS['darktable']}}}colorlabels/{{{xmp.NS['rdf']}}}Seq")
    assert seq2 is not None
    assert [li.text for li in seq2] == ["3", "2"]


def test_write_create_update_backup_and_dry_run(tmp_path: Path) -> None:
    img = tmp_path / "a.jpg"
    img.write_bytes(b"\xff\xd8 original bytes")
    digest = hashlib.sha256(img.read_bytes()).hexdigest()

    dry = xmp.write_sidecar(img, xmp.XmpUpdate(rating=5), dry_run=True)
    assert dry.action == "create" and not dry.sidecar.exists()

    first = xmp.write_sidecar(img, xmp.XmpUpdate(rating=5, label="Green", tags=["hero"]))
    assert first.action == "create" and first.sidecar.exists() and first.backup is None
    again = xmp.write_sidecar(img, xmp.XmpUpdate(rating=5, label="Green", tags=["hero"]))
    assert again.action == "unchanged"

    upd = xmp.write_sidecar(img, xmp.XmpUpdate(rating=1, label="Red", tags=["reject"]))
    assert upd.action == "update" and upd.backup is not None and upd.backup.exists()
    assert xmp.read_xmp(upd.backup).rating == 5
    data = xmp.read_xmp(upd.sidecar)
    assert (data.rating, data.label) == (1, "Red")
    assert data.subjects == ("best-shot:reject",)
    assert hashlib.sha256(img.read_bytes()).hexdigest() == digest  # original untouched
    assert not list(tmp_path.glob(".best-shot-*"))  # no temp files left behind


def test_read_fields_and_foreign_rating(tmp_path: Path) -> None:
    p = tmp_path / "f.xmp"
    p.write_text(FOREIGN, encoding="utf-8")
    data = xmp.read_xmp(p)
    assert data.rating == 2 and data.label is None and "family" in data.subjects
    p.write_text(xmp.render(xmp.XmpUpdate(fields={"Score": "0.5"})), encoding="utf-8")
    assert xmp.read_xmp(p).fields == {"Score": "0.5"}


def test_bare_rdf_root_is_accepted() -> None:
    bare = FOREIGN.split('<x:xmpmeta xmlns:x="adobe:ns:meta/">', 1)[1].split("</x:xmpmeta>")[0]
    assert "best-shot:hero" in xmp.render(xmp.XmpUpdate(tags=["hero"]), bare)


def test_validation() -> None:
    with pytest.raises(ValueError):
        xmp.XmpUpdate(rating=7)
    with pytest.raises(ValueError):
        xmp.parse("<html/>")


LEGACY = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:lr="http://ns.adobe.com/lightroom/1.0/"
    xmlns:burstpick="https://github.com/Shuvam1024/burstpick/ns/1.0/"
    burstpick:Score="0.42">
   <dc:subject><rdf:Bag><rdf:li>trip</rdf:li><rdf:li>burstpick:hero</rdf:li></rdf:Bag></dc:subject>
   <lr:hierarchicalSubject><rdf:Bag><rdf:li>burstpick|hero</rdf:li></rdf:Bag></lr:hierarchicalSubject>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"""


def test_sidecars_from_the_burstpick_release_are_migrated(tmp_path: Path) -> None:
    text = xmp.render(xmp.XmpUpdate(tags=["pick"], fields={"Score": "0.80"}), LEGACY)
    assert "burstpick" not in text
    path = tmp_path / "a.xmp"
    path.write_text(text)
    data = xmp.read_xmp(path)
    assert data.subjects == ("trip", "best-shot:pick")
    assert data.fields == {"Score": "0.80"}


def test_legacy_fields_are_still_read(tmp_path: Path) -> None:
    path = tmp_path / "old.xmp"
    path.write_text(LEGACY)
    assert xmp.read_xmp(path).fields == {"Score": "0.42"}
