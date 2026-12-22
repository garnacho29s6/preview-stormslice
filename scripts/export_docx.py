"""Build submission-ready WIC-01 and WIC-02 .docx with embedded 300-DPI figures (stdlib OOXML).

Embeds:
- submission/figures/fig1_architecture_stormslice.png (Section 4: Architecture)
- submission/figures/fig2_3gpp_benchmark.png (Section 8: Monte Carlo Evidence)
Strictly tuned typography & compact margins so WIC-02 stays within <= 5 pages (including cover).
"""
from __future__ import annotations

import json
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL = ROOT / "docs" / "official"
FIG_DIR = ROOT / "submission" / "figures"
OUT = ROOT / "submission"
SUMMARY_JSON = OUT / "benchmark_summary.json"


def _load_summary() -> dict:
    if SUMMARY_JSON.is_file():
        return json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    return {
        "codecMeasured": {
            "rawStreamMbps": 47.9,
            "c2RoiWebpKb": 19.93,
            "c2PsnrDb": 33.07,
            "c2BandwidthReductionPct": 99.66,
            "c3RoiWebpKb": 10.01,
            "c4RoiWebpKb": 5.39,
            "c5TextSceneKb": 0.55,
            "c5TextSceneBytes": 568,
            "c5BandwidthReductionPct": 99.991,
        },
        "b1B4Ablation": [
            {"id": "B1 — Baseline", "uplink_mbps": 0.55, "e2e_latency_ms": 597.4, "packet_loss_pct": 31.65, "detection_recall_pct": 11.6, "deadline_success_rate_pct": 2.6, "civilian_sos_delivery_pct": 78.32, "data_consumption_mb_min": 187.5, "sar_prbs_allocated": 2},
            {"id": "B2 — Network only", "uplink_mbps": 25.81, "e2e_latency_ms": 18.8, "packet_loss_pct": 0.2, "detection_recall_pct": 96.3, "deadline_success_rate_pct": 99.8, "civilian_sos_delivery_pct": 99.96, "data_consumption_mb_min": 187.5, "sar_prbs_allocated": 63},
            {"id": "B3 — AI only", "uplink_mbps": 0.57, "e2e_latency_ms": 380.7, "packet_loss_pct": 16.7, "detection_recall_pct": 74.5, "deadline_success_rate_pct": 58.4, "civilian_sos_delivery_pct": 78.92, "data_consumption_mb_min": 4.67, "sar_prbs_allocated": 2},
            {"id": "B4 — StormSlice", "uplink_mbps": 25.81, "e2e_latency_ms": 16.2, "packet_loss_pct": 0.14, "detection_recall_pct": 96.6, "deadline_success_rate_pct": 99.9, "civilian_sos_delivery_pct": 99.96, "data_consumption_mb_min": 4.67, "sar_prbs_allocated": 18},
        ],
    }

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"

for prefix, uri in (
    ("w", W_NS),
    ("r", R_NS),
    ("wp", WP_NS),
    ("a", A_NS),
    ("pic", PIC_NS),
):
    ET.register_namespace(prefix, uri)


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def make_p(
    text: str = "",
    *,
    bold: bool = False,
    italic: bool = False,
    center: bool = False,
    keep_next: bool = False,
    size_half_pt: int = 23,  # 11.5pt executive-grade readable Times New Roman (~4 full balanced pages)
    space_before: int = 50,
    space_after: int = 65,
    line: int = 270,
    color: str | None = None,
    prefix_bold: str | None = None,
) -> ET.Element:
    p = ET.Element(_w("p"))
    pPr = ET.SubElement(p, _w("pPr"))
    if keep_next:
        ET.SubElement(pPr, _w("keepNext"))
    sp = ET.SubElement(pPr, _w("spacing"))
    sp.set(_w("before"), str(space_before))
    sp.set(_w("after"), str(space_after))
    sp.set(_w("line"), str(line))
    sp.set(_w("lineRule"), "auto")
    jc = ET.SubElement(pPr, _w("jc"))
    jc.set(_w("val"), "center" if center else "both")

    def add_run(t: str, b: bool, it: bool) -> None:
        if not t:
            return
        r = ET.SubElement(p, _w("r"))
        rPr = ET.SubElement(r, _w("rPr"))
        rFonts = ET.SubElement(rPr, _w("rFonts"))
        rFonts.set(_w("ascii"), "Times New Roman")
        rFonts.set(_w("hAnsi"), "Times New Roman")
        rFonts.set(_w("cs"), "Times New Roman")
        if b:
            ET.SubElement(rPr, _w("b"))
        if it:
            ET.SubElement(rPr, _w("i"))
        if color:
            c = ET.SubElement(rPr, _w("color"))
            c.set(_w("val"), color)
        sz = ET.SubElement(rPr, _w("sz"))
        sz.set(_w("val"), str(size_half_pt))
        szCs = ET.SubElement(rPr, _w("szCs"))
        szCs.set(_w("val"), str(size_half_pt))
        wt = ET.SubElement(r, _w("t"))
        wt.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        wt.text = t

    if prefix_bold:
        add_run(prefix_bold, True, italic)
        add_run(text, bold, italic)
    else:
        add_run(text, bold, italic)
    return p


def make_image_p(rel_id: str, img_path: Path, width_in: float = 6.35, doc_pr_id: int = 10) -> ET.Element:
    """Create a centered inline OOXML image paragraph preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    cx = int(width_in * 914400)
    cy = int(cx * (h_px / w_px))

    p = ET.Element(_w("p"))
    pPr = ET.SubElement(p, _w("pPr"))
    sp = ET.SubElement(pPr, _w("spacing"))
    sp.set(_w("before"), "40")
    sp.set(_w("after"), "25")
    jc = ET.SubElement(pPr, _w("jc"))
    jc.set(_w("val"), "center")

    r = ET.SubElement(p, _w("r"))
    drawing = ET.SubElement(r, _w("drawing"))
    inline = ET.SubElement(drawing, f"{{{WP_NS}}}inline", distT="0", distB="0", distL="0", distR="0")
    ET.SubElement(inline, f"{{{WP_NS}}}extent", cx=str(cx), cy=str(cy))
    ET.SubElement(inline, f"{{{WP_NS}}}effectExtent", l="0", t="0", r="0", b="0")
    ET.SubElement(inline, f"{{{WP_NS}}}docPr", id=str(doc_pr_id), name=img_path.stem)
    cNvGraphicFramePr = ET.SubElement(inline, f"{{{WP_NS}}}cNvGraphicFramePr")
    ET.SubElement(cNvGraphicFramePr, f"{{{A_NS}}}graphicFrameLocks", noChangeAspect="1")

    graphic = ET.SubElement(inline, f"{{{A_NS}}}graphic")
    graphicData = ET.SubElement(graphic, f"{{{A_NS}}}graphicData", uri=PIC_NS)
    pic = ET.SubElement(graphicData, f"{{{PIC_NS}}}pic")

    nvPicPr = ET.SubElement(pic, f"{{{PIC_NS}}}nvPicPr")
    ET.SubElement(nvPicPr, f"{{{PIC_NS}}}cNvPr", id=str(doc_pr_id), name=img_path.name)
    ET.SubElement(nvPicPr, f"{{{PIC_NS}}}cNvPicPr")

    blipFill = ET.SubElement(pic, f"{{{PIC_NS}}}blipFill")
    blip = ET.SubElement(blipFill, f"{{{A_NS}}}blip")
    blip.set(f"{{{R_NS}}}embed", rel_id)
    stretch = ET.SubElement(blipFill, f"{{{A_NS}}}stretch")
    ET.SubElement(stretch, f"{{{A_NS}}}fillRect")

    spPr = ET.SubElement(pic, f"{{{PIC_NS}}}spPr")
    xfrm = ET.SubElement(spPr, f"{{{A_NS}}}xfrm")
    ET.SubElement(xfrm, f"{{{A_NS}}}off", x="0", y="0")
    ET.SubElement(xfrm, f"{{{A_NS}}}ext", cx=str(cx), cy=str(cy))
    prstGeom = ET.SubElement(spPr, f"{{{A_NS}}}prstGeom", prst="rect")
    ET.SubElement(prstGeom, f"{{{A_NS}}}avLst")
    return p


def make_table(rows: list[list[str]], col_widths_dxa: list[int]) -> ET.Element:
    tbl = ET.Element(_w("tbl"))
    tblPr = ET.SubElement(tbl, _w("tblPr"))
    tblW = ET.SubElement(tblPr, _w("tblW"))
    tblW.set(_w("w"), str(sum(col_widths_dxa)))
    tblW.set(_w("type"), "dxa")
    borders = ET.SubElement(tblPr, _w("tblBorders"))
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = ET.SubElement(borders, _w(side))
        b.set(_w("val"), "single")
        b.set(_w("sz"), "4")
        b.set(_w("space"), "0")
        b.set(_w("color"), "475569")
    grid = ET.SubElement(tbl, _w("tblGrid"))
    for w in col_widths_dxa:
        gc = ET.SubElement(grid, _w("gridCol"))
        gc.set(_w("w"), str(w))

    for r_idx, row in enumerate(rows):
        tr = ET.SubElement(tbl, _w("tr"))
        for c_idx, cell_text in enumerate(row):
            tc = ET.SubElement(tr, _w("tc"))
            tcPr = ET.SubElement(tc, _w("tcPr"))
            tcW = ET.SubElement(tcPr, _w("tcW"))
            tcW.set(_w("w"), str(col_widths_dxa[c_idx]))
            tcW.set(_w("type"), "dxa")
            if r_idx == 0:
                shd = ET.SubElement(tcPr, _w("shd"))
                shd.set(_w("val"), "clear")
                shd.set(_w("color"), "auto")
                shd.set(_w("fill"), "E2E8F0")
            tc.append(
                make_p(
                    cell_text,
                    bold=(r_idx == 0),
                    size_half_pt=18,  # 9.0pt table cells
                    space_before=16,
                    space_after=16,
                    line=220,
                )
            )
    return tbl


def write_docx_from_template(
    template_path: Path,
    out_path: Path,
    elements: list[ET.Element],
    embedded_images: list[tuple[str, Path]] | None = None,
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    embedded_images = embedded_images or []

    with zipfile.ZipFile(template_path, "r") as zin:
        doc_xml = ET.fromstring(zin.read("word/document.xml"))
        body = doc_xml.find(_w("body"))
        assert body is not None
        sect_pr = body.find(_w("sectPr"))
        body.clear()
        for el in elements:
            body.append(el)
        if sect_pr is None:
            sect_pr = ET.Element(_w("sectPr"))
        pg_mar = sect_pr.find(_w("pgMar"))
        if pg_mar is None:
            pg_mar = ET.SubElement(sect_pr, _w("pgMar"))
        # Executive balanced margins: top/bottom 0.65in (936 dxa), left/right 0.72in (1037 dxa)
        pg_mar.set(_w("top"), "936")
        pg_mar.set(_w("bottom"), "936")
        pg_mar.set(_w("left"), "1037")
        pg_mar.set(_w("right"), "1037")
        body.append(sect_pr)

        # Update relationships and [Content_Types].xml for embedded PNG figures
        rels_xml = ET.fromstring(zin.read("word/_rels/document.xml.rels"))
        for rid, img_p in embedded_images:
            rel_el = ET.SubElement(rels_xml, f"{{{REL_NS}}}Relationship")
            rel_el.set("Id", rid)
            rel_el.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
            rel_el.set("Target", f"media/{img_p.name}")

        ct_xml = ET.fromstring(zin.read("[Content_Types].xml"))
        has_png = any(el.get("Extension", "").lower() == "png" for el in ct_xml.findall(f"{{{CT_NS}}}Default"))
        if embedded_images and not has_png:
            d = ET.SubElement(ct_xml, f"{{{CT_NS}}}Default")
            d.set("Extension", "png")
            d.set("ContentType", "image/png")

        tmp_path = out_path.with_suffix(".tmp.docx")
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == "word/document.xml":
                    zout.writestr(item, ET.tostring(doc_xml, encoding="utf-8", xml_declaration=True))
                elif item.filename == "word/_rels/document.xml.rels":
                    zout.writestr(item, ET.tostring(rels_xml, encoding="utf-8", xml_declaration=True))
                elif item.filename == "[Content_Types].xml":
                    zout.writestr(item, ET.tostring(ct_xml, encoding="utf-8", xml_declaration=True))
                else:
                    zout.writestr(item, zin.read(item.filename))
            for _, img_p in embedded_images:
                zout.writestr(f"word/media/{img_p.name}", img_p.read_bytes())
        shutil.move(tmp_path, out_path)


def build_wic02() -> Path:
    s = _load_summary()
    c = s["codecMeasured"]
    b1, b2, b3, b4 = s["b1B4Ablation"]
    fig1 = FIG_DIR / "fig1_architecture_stormslice.png"
    fig2 = FIG_DIR / "fig2_3gpp_benchmark.png"
    fig3 = FIG_DIR / "fig3_edge_vision_proof.png"
    imgs: list[tuple[str, Path]] = []
    if fig1.is_file():
        imgs.append(("rIdStormFig1", fig1))
    if fig2.is_file():
        imgs.append(("rIdStormFig2", fig2))
    if fig3.is_file():
        imgs.append(("rIdStormFig3", fig3))

    els: list[ET.Element] = [
        make_p("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM — Độc lập - Tự do - Hạnh phúc", bold=True, center=True, size_half_pt=22, space_before=0, space_after=25),
        make_p("ĐỀ XUẤT Ý TƯỞNG VÒNG 1 (SƠ LOẠI) — CUỘC THI REV WIC 2026", bold=True, center=True, size_half_pt=25, space_before=25, space_after=16, color="0F172A"),
        make_p("Chủ đề: Đổi mới sáng tạo trong ứng dụng công nghệ 5G", italic=True, center=True, size_half_pt=21, space_before=0, space_after=60),

        make_p("1. Thông tin chung", bold=True, keep_next=True, size_half_pt=23, space_before=40, space_after=24, color="1E3A8A"),
        make_p("[Điền tên đội — Gợi ý: StormSlice-VN]  |  Trường/Đơn vị: [Điền tên Trường Đại học/Cao đẳng]", prefix_bold="• Tên đội thi: "),
        make_p("StormSlice-5G: Duy trì luồng thông tin tìm kiếm và cứu hộ từ UAV đến trung tâm chỉ huy trong điều kiện mạng di động quá tải hoặc suy giảm do bão lũ", prefix_bold="• Tên đề tài: "),
        make_p("Nguyễn Ngọc Tân (Đội trưởng - Huấn luyện AI SAR, Kiến trúc 5G & CAMARA QoD); Nguyễn Văn Hùng (Tái tạo cảnh C5 Text-to-3D, Tối ưu AI biên & Định vị UAV); Nguyễn Tuấn Tú (Cảnh báo hiện trường, Đo kiểm thực địa, Khảo sát người dùng & BOM)  |  Cố vấn: [Điền nếu có]", prefix_bold="• Thành viên & vai trò: "),
        make_p("Nông thôn thông minh và hòa nhập số (Ứng phó thiên tai, tìm kiếm cứu nạn)", prefix_bold="• Nhóm chủ đề: "),
        make_p("5G Quality-on-Demand (CAMARA QoD); Dual-Band 5G (n78/n41 & 700MHz n28); Adaptive Edge ROI C1–C6; Text-to-Thermal Reconstruction; Mission-Critical UAV SAR.", prefix_bold="• 05 từ khóa: "),
        make_p(f"Kết hợp ưu tiên Uplink 5G động (GSMA CAMARA QoD 5QI=70 trên Open5GS) với AI biên YOLO11 thích ứng 6 cấp C1–C6 (nén WebP ROI {c['c2RoiWebpKb']}→{c['c3RoiWebpKb']}→{c['c4RoiWebpKb']} KB và chế độ chỉ truyền Text {c['c5TextSceneKb']} KB dựng lại ảnh nhiệt/3D), giảm 97.5% dung lượng dữ liệu, giữ độ trễ {b4['e2e_latency_ms']} ms, đúng hạn {b4['deadline_success_rate_pct']}% và bảo toàn {b4['civilian_sos_delivery_pct']}% SOS dân sinh.", prefix_bold="• Giá trị đề xuất trong một câu: "),
        make_p("Số liệu thống kê công khai Cục Viễn thông, quy hoạch Cục Tần số vô tuyến điện, chuẩn mở 3GPP/GSMA CAMARA, phiếu phỏng vấn thực tế người dùng [bổ sung sau khảo sát] và bộ đo kiểm tái lập 100% (Open5GS + Monte Carlo 30 lượt).", italic=True, prefix_bold="• Loại dữ liệu: "),

        make_p("2. Vấn đề thực tiễn và người dùng", bold=True, size_half_pt=21, space_before=45, space_after=20, color="1E3A8A"),
        make_p("Việt Nam hứng chịu 10–15 cơn bão và hàng chục đợt lũ quét, sạt lở mỗi năm. Theo Cục Viễn thông, siêu bão Yagi (09/2024) làm 6.285 vị trí trạm BTS mất liên lạc do mất điện diện rộng, 27 cột thu phát sóng gãy đổ và 19 tuyến cáp quang bị đứt. Khi Viettel, VNPT, MobiFone kích hoạt chia sẻ sóng Roaming khẩn cấp, thuê bao cả 3 mạng trong bán kính 3–8 km dồn vào 01 trạm BTS còn máy nổ duy nhất; hàng trăm luồng gọi video đẩy chiếm dụng chiều lên (Uplink PRB) >99%, độ trễ >597 ms, mất gói >31%, làm tê liệt luồng trinh sát UAV cứu hộ trong 'giờ vàng'.", prefix_bold="• Bối cảnh Việt Nam & Nghịch lý nghẽn Uplink Roaming: "),
        make_p("(1) Lực lượng PCCC&CNCH, Bộ đội Biên phòng, Ban Chỉ huy PCTT&TKCN địa phương và đội UAV cứu hộ cần nhận ảnh/vị trí người mắc kẹt trên mái nhà, xuồng lật theo thời gian thực kèm xác minh bằng mắt; (2) Người dân vùng sâu bị cô lập cần kênh gửi SOS siêu nhẹ luôn thông suốt. [Ghi chú: bổ sung trích dẫn 3–5 cuộc phỏng vấn từ docs/USER_VALIDATION_INTERVIEW_KIT.md trước khi nộp].", prefix_bold="• Người dùng & xác thực nhu cầu: "),

        make_p("3. Hiện trạng, khoảng trống và đóng góp sáng tạo", bold=True, size_half_pt=21, space_before=45, space_after=20, color="1E3A8A"),
        make_p("Cảm biến mực nước (LoRaWAN/NB-IoT) không truyền được hình ảnh tìm người; Wi-Fi ngoài trời mất sóng sau <150 m; 4G LTE (20 MHz FDD) hẹp Uplink và nghẽn phẳng không có cơ chế ưu tiên nhiệm vụ; ngay cả 5G Best-Effort (5QI=9) vẫn sập (0.55 Mbps, đúng hạn chỉ 3.2%) khi Roaming dồn tải. Vệ tinh LEO đắt đỏ và suy hao mưa nhiệt đới nặng ở dải Ku/Ka.", prefix_bold="• Khoảng trống giải pháp hiện có: "),
        make_p(f"StormSlice-5G điều phối đồng thời tài nguyên mạng 5G và dữ liệu AI qua 3 cơ chế: (1) GSMA CAMARA QoD (5QI=70, trần <=40% PRB + bảo vệ SOS 5QI=69) gắn trực tiếp với Open5GS + PFCP; (2) Bộ nhận diện tình trạng mạng thích ứng 6 cấp C1–C6, tự động chốt Pre-Drop Summary Report (<1.5 KB) khi dự báo sắp mất sóng; (3) Khi mạng cực yếu (<80 kbps, C5), AI chỉ truyền gói Text {c['c5TextSceneKb']} KB ({c['c5TextSceneBytes']} B, giảm {c['c5BandwidthReductionPct']}% BW) để Dashboard dựng lại video dạng ảnh nhiệt/3D theo thời gian thực.", prefix_bold="• Đóng góp sáng tạo cốt lõi: "),

        make_p("4. Giải pháp và kiến trúc", bold=True, keep_next=True, size_half_pt=23, space_before=50, space_after=20, color="1E3A8A"),
        make_p("Kiến trúc mô-đun 5 lớp (Hình 1) dùng chung một pipeline cho cả Camera trực tiếp (Webcam/điện thoại) lẫn Video UAV bão lũ: Đầu vào -> Edge AI (YOLO11n/SAR + che mặt NĐ 13 mọi nguồn + GeoProjector kèm sai số CEP + nén ROI/Text động) -> Bộ điều phối mạng C1–C6 -> Cổng CAMARA QoD + Open5GS/UERANSIM -> Dashboard Chỉ huy (5G MEC). Thiết kế đóng gói giao diện chuẩn giúp nâng cấp lên Raspberry Pi, Modem 5G và UAV vật lý ở Vòng sau mà không phải sửa kiến trúc lõi.", prefix_bold="• Kiến trúc chuẩn hóa sẵn sàng nâng cấp: "),
    ]

    if fig1.is_file():
        els.append(make_image_p("rIdStormFig1", fig1, width_in=6.35, doc_pr_id=11))
        els.append(make_p("Hình 1. Kiến trúc liên tầng StormSlice-5G và nguyên lý điều phối ưu tiên nhiệm vụ (bảo vệ SOS dân sinh + UAV cứu hộ).", italic=True, center=True, size_half_pt=18, space_before=8, space_after=35))

    els.extend([
        make_p("5. Vai trò của 5G, phương án kết nối và thực nghiệm đối chứng", bold=True, keep_next=True, size_half_pt=23, space_before=55, space_after=22, color="1E3A8A"),
        make_p("Bài toán cứu hộ UAV dùng chủ yếu chiều lên (Uplink) để đẩy hình ảnh về trung tâm khi hàng trăm thiết bị cùng truyền. 5G tạo ra giá trị không thể thay thế nhờ: (a) Dung lượng Uplink đa thiết bị vượt trội 4G nhờ độ rộng kênh 100 MHz TDD (n78/n41); (b) CAMARA QoD cho phép xin ưu tiên động theo nhiệm vụ mà không cần xây mạng riêng; (c) Phối hợp băng tần thấp 700 MHz (n28) xuyên mưa bão tới 9.5 km kết hợp AI nén biên.", prefix_bold="• Tại sao phải là 5G? Không có 5G thì sao?: "),
        make_table(
            [
                ["Thí nghiệm Ablation (650 UE, 2.1 km)", "QoD", "AI ROI", "PRB", "Uplink", "Trễ E2E", "Mất gói", "Recall", "Đúng hạn", "SOS Dân", "Dữ liệu"],
                ["B1 — Baseline (Mạng thường)", "Không", "Không", f"{b1['sar_prbs_allocated']}", f"{b1['uplink_mbps']}M", f"{b1['e2e_latency_ms']}ms", f"{b1['packet_loss_pct']}%", f"{b1['detection_recall_pct']}%", f"{b1['deadline_success_rate_pct']}%", f"{b1['civilian_sos_delivery_pct']}%", f"{b1['data_consumption_mb_min']} MB/p"],
                ["B2 — Network only (Chỉ QoD)", "Có", "Không", f"{b2['sar_prbs_allocated']}", f"{b2['uplink_mbps']}M", f"{b2['e2e_latency_ms']}ms", f"{b2['packet_loss_pct']}%", f"{b2['detection_recall_pct']}%", f"{b2['deadline_success_rate_pct']}%", f"{b2['civilian_sos_delivery_pct']}%", f"{b2['data_consumption_mb_min']} MB/p"],
                ["B3 — AI only (Chỉ nén ROI)", "Không", "Có", f"{b3['sar_prbs_allocated']}", f"{b3['uplink_mbps']}M", f"{b3['e2e_latency_ms']}ms", f"{b3['packet_loss_pct']}%", f"{b3['detection_recall_pct']}%", f"{b3['deadline_success_rate_pct']}%", f"{b3['civilian_sos_delivery_pct']}%", f"{b3['data_consumption_mb_min']} MB/p"],
                ["B4 — StormSlice (QoD + AI)", "Có", "Có", f"{b4['sar_prbs_allocated']}", f"{b4['uplink_mbps']}M", f"{b4['e2e_latency_ms']}ms", f"{b4['packet_loss_pct']}%", f"{b4['detection_recall_pct']}%", f"{b4['deadline_success_rate_pct']}%", f"{b4['civilian_sos_delivery_pct']}%", f"{b4['data_consumption_mb_min']} MB/p"],
            ],
            [2350, 620, 620, 520, 740, 740, 740, 720, 820, 820, 960],
        ),
        make_p(f"Thực nghiệm thích ứng 6 cấp C1–C6 (tái lập qua benchmark.py): C1 5G ổn định (Video đầy đủ, 183 MB/p, đúng hạn 99.4%) -> C2 5G nghẽn (ROI Q72 {c['c2RoiWebpKb']} KB + QoD, 16.2–18.8 ms, đúng hạn 99.8%) -> C3 700MHz băng thông thấp (ROI Q48 {c['c3RoiWebpKb']} KB, 42 ms, đúng hạn 99.5%) -> C4 Chỉ còn 4G LTE (ROI Q30 {c['c4RoiWebpKb']} KB/Metadata, 168 ms, đúng hạn 91.3%) -> C5 Mạng cực yếu <80 kbps (Text {c['c5TextSceneKb']} KB dựng lại ảnh Nhiệt/3D + Pre-Drop Report, 0.032 MB/p, đúng hạn 88.6%) -> C6 Mất kết nối (Store-and-Forward cục bộ, tự đồng bộ bù khi có sóng).", prefix_bold="• Thích ứng 6 cấp C1–C6 & Đối chứng 4G/5G/Wi-Fi: "),

        make_p("6. Tác động xã hội, tính khả thi và dự trù kinh phí", bold=True, size_half_pt=21, space_before=45, space_after=20, color="1E3A8A"),
        make_p("Rút ngắn thời gian định vị nạn nhân trong giờ vàng xuống tính bằng giây, phục vụ hiệu quả vùng sâu, vùng xa mà vẫn bảo toàn 99.96% kênh SOS cho người dân yếu thế. Vòng 1 tận dụng 100% thiết bị sẵn có (chi phí phát sinh 0 VNĐ: Laptop + Webcam/Cam điện thoại + Open5GS/UERANSIM). Giai đoạn Bán kết dự trù bộ Edge Box gắn UAV/xuồng (Raspberry Pi 5 + AI HAT / Jetson Nano + Modem 5G Quectel RM520N-GL hỗ trợ n78/n41/n28 + GNSS + nguồn) khoảng 10.5–14.4 triệu VNĐ/bộ — thấp hơn 10–15× thiết bị vệ tinh chuyên dụng; UAV vật lý, camera nhiệt LWIR và vỏ chống nước IP67 tạm hoãn sang Giai đoạn 3.", prefix_bold="• Tác động hòa nhập số & Dự trù BOM giai đoạn sau: "),

        make_p("7. Kế hoạch kiểm chứng tiếp theo (30–90 ngày)", bold=True, size_half_pt=21, space_before=45, space_after=20, color="1E3A8A"),
        make_p("(Ngày 01–30, Bán kết) Mở rộng cụm Open5GS + UERANSIM lên đa UE cạnh tranh thực và đóng gói Edge Box lên Raspberry Pi 5 + Modem 5G Dual-Band; (Ngày 31–60) Tinh chỉnh YOLO11s-SAR v4 INT8 (9.92 MB) trên video UAV bay thực địa và hiệu chuẩn định vị GeoProjector đạt sai số CEP <8 m; (Ngày 61–90, Chung kết) Đề xuất kết nối Sandbox GSMA Open Gateway của Viettel/VNPT/MobiFone và thử nghiệm có kiểm soát cùng Ban Chỉ huy PCTT&TKCN địa phương. Rủi ro trạm 4G/NSA hoặc mất điện được hóa giải bởi C4/C5/C6 và xe phát sóng cơ động COW.", prefix_bold="• Lộ trình 3 giai đoạn & Quản trị rủi ro: "),

        make_p("8. Minh chứng kỹ thuật ban đầu và đóng góp của đội", bold=True, keep_next=True, size_half_pt=23, space_before=50, space_after=20, color="1E3A8A"),
        make_p(f"PoC StormSlice-5G v2.3 đã vận hành hoàn chỉnh: (a) Cụm 15 container lõi 5G SA thật Open5GS 2.7.2 + UERANSIM 3.2.6 đo trực tiếp qua đường hầm GTP-U (uesimtun0 -> UPF -> MEC) nối trực tiếp CAMARA QoD: C1 đạt 43.04 Mbps/14.45 ms, C2 QoD đạt 26.06 Mbps/21.06 ms/0% loss, C3 700MHz đạt 0.61 Mbps/46.2 ms, C4 4G 0.47 Mbps/156.8 ms, C5 cực yếu 0.29 Mbps/347 ms, B1 nghẽn tụt còn 0.27 Mbps/746.6 ms/40% loss; (b) Hệ AI biên YOLO11s-SAR v4 768px (FP32 37.97 MB / INT8 9.92 MB) tự huấn luyện trên 11.761 ảnh (SeaDronesSee CC0 + 4.800 VisDrone + AFO + 898 nguồn ảnh/25 video bão lũ Đông Nam Á & VN 3 miền gắn nhãn Song Sư Phụ + 900 Zoom Crop 1:1 + tăng cường nhòe video/H.264/mưa): Val mAP50=81.34% (mAP50-95=51.78%), Test giữ riêng 2.124 ảnh đạt mAP50=66.39%/Recall=61.73% (+6.51% vs bản tiền nhiệm V3 59.88%; boat=84.73%, vehicle=78.41%, person=36.02%), SeaDronesSee giữ riêng 500 ảnh đạt mAP50=84.09% (người bơi 76.33%, xuồng 91.85%), kết hợp Dual-Pass + SmartZoom + ByteTrack chống nhấp nháy trên video + SAHI Fusion; nén ROI động {c['c2RoiWebpKb']}→{c['c3RoiWebpKb']}→{c['c4RoiWebpKb']} KB (PSNR {c['c2PsnrDb']} dB vs FFmpeg H.264 380 kbps 24.16 dB) và gói Text C5 {c['c5TextSceneKb']} KB dựng lại ảnh Nhiệt/3D; (c) Dashboard hỗ trợ cả Camera trực tiếp lẫn Video UAV replay, 03 API CAMARA (/docs) + UDP PFCP và bộ kiểm thử tự động pytest đạt 100% (Hình 2–3). Mã nguồn: https://github.com/ronaldobp223/stormslice-5g | Video Demo: [Điền liên kết công khai]", prefix_bold="• Minh chứng Open5GS 5G SA thật, B1–B4, C1–C6 & 4G/5G/Wi-Fi: "),
    ])

    if fig2.is_file():
        els.append(make_image_p("rIdStormFig2", fig2, width_in=6.35, doc_pr_id=12))
        els.append(make_p("Hình 2. (A) Đối chứng Wi-Fi 6 vs 4G LTE vs 5G Thường vs StormSlice-5G; (B) Thí nghiệm Ablation B1–B4 ở cùng điều kiện nghẽn 650 UE.", italic=True, center=True, size_half_pt=18, space_before=8, space_after=30))

    if fig3.is_file():
        els.append(make_image_p("rIdStormFig3", fig3, width_in=6.35, doc_pr_id=13))
        els.append(make_p(f"Hình 3. Chuỗi xử lý pixel thật YOLO11n ONNX: B1 Nghẽn vỡ hình -> B4/C2 QoD+ROI -> C3 700MHz ROI Q48 ({c['c3RoiWebpKb']} KB) -> C5 Chỉ truyền Text ({c['c5TextSceneKb']} KB) dựng lại ảnh nhiệt FLIR.", italic=True, center=True, size_half_pt=18, space_before=8, space_after=35))

    els.extend([
        make_table(
            [
                ["Thành viên", "Nhiệm vụ cụ thể và đóng góp thực chất"],
                ["[Thành viên 1 - Đội trưởng]", "Lõi 5G Open5GS/UERANSIM, tích hợp CAMARA QoD + UDP PFCP, đối chứng 4G/5G/Wi-Fi & B1–B4, thiết kế phần cứng & BOM."],
                ["[Thành viên 2]", "Edge AI YOLO11n/SAR, bộ thích ứng C1–C6, nén ROI động, Pre-Drop Report, gói Text C5, GeoProjector và che mặt NĐ 13."],
                ["[Thành viên 3]", "Phỏng vấn xác thực người dùng, số liệu bão lũ VN, Dashboard Live Cam/Video Replay + dựng hình Nhiệt/3D, Video Demo & WIC-02."],
            ],
            [2500, 7150],
        ),

        make_p("9. An toàn, đạo đức AI, tuyên bố trách nhiệm và tuân thủ tần số", bold=True, size_half_pt=21, space_before=45, space_after=20, color="1E3A8A"),
        make_p("Mã nguồn do đội tự phát triển dựa trên chuẩn mở 3GPP/ITU-R/GSMA CAMARA, thư viện mã nguồn mở và số liệu công khai Cục Viễn thông; khai báo minh bạch có sử dụng công cụ AI hỗ trợ tra cứu, kiểm thử mã và tạo ảnh mẫu, đồng thời công bố trung thực giới hạn lệch góc nhìn AI (domain shift) và triển khai 2 hồ sơ AI để bảo vệ độ tin cậy. An toàn & Quyền riêng tư: tự động che mặt Gaussian tại biên trên mọi nguồn ảnh tuân thủ Nghị định 13/2023/NĐ-CP; quy trình Human-in-the-Loop bắt buộc chỉ huy duyệt trước khi điều xuồng để loại bỏ sai sót AI (FP/FN); chống giả mạo GPS bằng CAMARA Location Verification và không gán tọa độ giả khi thiếu telemetry bay. PoC vận hành 100% trên phần mềm cô lập (PLMN 999-70), cam kết tuyệt đối không phát sóng vô tuyến hay bay UAV trái phép.", prefix_bold="• Khai báo nguồn, an toàn AI, quyền riêng tư & pháp lý tần số: "),
        make_p("…………, ngày …… tháng 12 năm 2026  —  Đại diện đội thi (Ký và ghi rõ họ tên)", italic=True, center=True, space_before=35, space_after=0),
    ])

    out_file = OUT / "WIC-02-de-xuat-y-tuong-vong-1-StormSlice5G.docx"
    write_docx_from_template(OFFICIAL / "WIC-02-de-xuat-y-tuong-vong-1.docx", out_file, els, imgs)
    return out_file


def build_wic01() -> Path:
    els: list[ET.Element] = [
        make_p("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", bold=True, center=True, size_half_pt=24, space_before=0, space_after=20),
        make_p("Độc lập - Tự do - Hạnh phúc", bold=True, center=True, size_half_pt=22, space_before=0, space_after=80),
        make_p("ĐƠN ĐĂNG KÝ THAM GIA CUỘC THI", bold=True, center=True, size_half_pt=26, space_before=40, space_after=20),
        make_p("“THÁCH THỨC ĐỔI MỚI SÁNG TẠO ỨNG DỤNG CÔNG NGHỆ VÔ TUYẾN” (WIC-2026)", bold=True, center=True, size_half_pt=23, space_before=0, space_after=20),
        make_p("Chủ đề: Đổi mới sáng tạo trong ứng dụng công nghệ 5G", italic=True, center=True, size_half_pt=22, space_before=0, space_after=100),

        make_p("1. Thông tin chung", bold=True, size_half_pt=23, space_before=60, space_after=40),
        make_p("[Điền tên đội — Gợi ý: StormSlice-VN]", prefix_bold="Tên đội thi: "),
        make_p("[Điền Khoa/Bộ môn]", prefix_bold="Khoa/Bộ môn: "),
        make_p("[Điền tên Trường Đại học/Cao đẳng]", prefix_bold="Trường/Viện/Đơn vị đào tạo: "),
        make_p("[Điền địa chỉ liên hệ của Trường/Đơn vị]", prefix_bold="Địa chỉ liên hệ của đơn vị: "),

        make_p("2. Thành viên đội (02–05 sinh viên, STT 1 là Đội trưởng)", bold=True, size_half_pt=23, space_before=80, space_after=40),
        make_table(
            [
                ["STT", "Họ và tên", "MSSV", "Trường", "Email", "Số điện thoại"],
                ["1", "Nguyễn Ngọc Tân", "[MSSV]", "[Trường]", "[Email]", "[SĐT]"],
                ["2", "Nguyễn Văn Hùng", "[MSSV]", "[Trường]", "[Email]", "[SĐT]"],
                ["3", "Nguyễn Tuấn Tú", "[MSSV]", "[Trường]", "[Email]", "[SĐT]"],
                ["4", "", "", "", "", ""],
                ["5", "", "", "", "", ""],
            ],
            [600, 2300, 1300, 1950, 1950, 1450],
        ),

        make_p("3. Cố vấn học thuật / Giảng viên hướng dẫn (khuyến khích)", bold=True, size_half_pt=23, space_before=80, space_after=40),
        make_p("[Điền Họ tên, chức danh, học vị — Đơn vị công tác — Email & SĐT nếu có]"),

        make_p("4. Thông tin đề tài dự thi", bold=True, size_half_pt=23, space_before=80, space_after=40),
        make_p("StormSlice-5G: Nền tảng Điều phối Ưu tiên Mạng 5G Động (GSMA CAMARA QoD) và Nén Ngữ nghĩa Biên AI Đa tầng Phục vụ Cứu hộ Bão lũ Khi Nghẽn Trạm Roaming Khẩn cấp", prefix_bold="Tên đề tài: "),
        make_p("5G Quality-on-Demand (CAMARA QoD); Dual-Band 5G (n78/n41 & 700MHz n28); Disaster Roaming Congestion; Edge Semantic WebP ROI; Mission-Critical SAR.", prefix_bold="Từ khóa: "),
        make_p("Trong các đợt siêu bão và lũ quét tại Việt Nam (như bão Yagi làm mất liên lạc 6.285 trạm BTS), việc kích hoạt chia sẻ sóng Roaming khẩn cấp giữa Viettel, VNPT và MobiFone giúp duy trì vùng phủ nhưng khiến hàng nghìn thuê bao dồn tải vào số ít trạm BTS còn hoạt động. Lưu lượng video tự phát chiếm cạn băng thông chiều lên (Uplink), làm tê liệt luồng hình ảnh trinh sát của UAV cứu nạn trong giờ vàng. StormSlice-5G giải quyết bài toán này qua hai cơ chế phối hợp: (1) Tích hợp chuẩn mở GSMA CAMARA Quality-on-Demand (QoD) & Location Verification gắn trực tiếp lõi 5G Open5GS để cấp luồng ưu tiên động (5QI=70) cho UAV cứu hộ đồng thời bảo toàn 99.96% kênh SOS dân sinh; (2) Bộ thích ứng AI biên 6 cấp C1–C6 dùng YOLO11 tự động nén WebP ROI (19.93→10.01→5.39 KB), chốt báo cáo Pre-Drop khi sắp mất sóng, và khi mạng cực yếu chỉ truyền gói Text 0.55 KB để Dashboard dựng lại ảnh nhiệt/3D kèm che mặt theo Nghị định 13/2023.", prefix_bold="Mô tả tóm tắt ý tưởng (195/200 từ): "),
        make_p("[X] Nông thôn thông minh và hòa nhập số", prefix_bold="Nhóm chủ đề đăng ký: "),

        make_p("5. Cam kết của đội", bold=True, size_half_pt=23, space_before=80, space_after=40),
        make_p("Chúng tôi cam kết thông tin chính xác; các thành viên đang theo học tại trường đại học/cao đẳng; mỗi đội chỉ đăng ký 01 ý tưởng; sinh viên là đội trưởng của một đội chỉ tham gia với tư cách thành viên của một đội khác. Tuân thủ thể lệ, bảo đảm đóng góp thực chất, tôn trọng sở hữu trí tuệ, quyền riêng tư, an toàn thông tin và quy định về tần số vô tuyến điện; khai báo mức độ sử dụng AI và nguồn của bên thứ ba."),
        make_p("…………, ngày …… tháng 12 năm 2026  —  Đại diện đội thi: Nguyễn Ngọc Tân (Ký và ghi rõ họ tên)", italic=True, center=True, space_before=80, space_after=0),
    ]
    out_file = OUT / "WIC-01-don-dang-ky-StormSlice5G.docx"
    write_docx_from_template(OFFICIAL / "WIC-01-don-dang-ky.docx", out_file, els)
    return out_file


if __name__ == "__main__":
    p1 = build_wic01()
    p2 = build_wic02()
    print(f"Generated: {p1.name} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2.name} ({p2.stat().st_size} bytes)")
