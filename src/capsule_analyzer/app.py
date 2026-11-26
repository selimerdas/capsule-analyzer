"""Browser interface (Streamlit).  Run with:  capsule-analyzer app"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from capsule_analyzer import __version__
from capsule_analyzer.core import analyze_image
from capsule_analyzer.measure import pixel_circularity_limit, summarize
from capsule_analyzer.report import (distribution_figure, fig_to_png, overlay,
                                     single_image_excel, to_excel)
from capsule_analyzer.segment import SegParams
from capsule_analyzer.stats import DEFAULT_PATTERN, batch_table, compare_groups, parse_name

T = {
    "tr": {
        "title": "Kapsül Boyut ve Küresellik Analizi",
        "intro": "Milimetrik kağıt üzerinde çekilmiş kapsül fotoğraflarını yükleyin. Ölçek kağıttan "
                 "otomatik bulunur; her kapsül için çap, küresellik faktörü (SF) ve şekil "
                 "tanımlayıcıları hesaplanır.",
        "upload": "Fotoğrafları yükleyin (JPG/PNG/TIFF)",
        "settings": "Ayarlar", "scale": "Ölçek", "auto": "Otomatik (milimetrik kağıt)",
        "manual": "Elle (px/mm)", "ppm": "Piksel / mm", "sfthr": "SF eşiği (küresel kabul)",
        "adv": "Gelişmiş", "thr": "Renk eşiği (0 = otomatik)", "mind": "En küçük çap (mm)",
        "maxd": "En büyük çap (mm, 0 = sınırsız)", "edge": "Kenardan kesilen kapsülleri dışla",
        "pattern": "Dosya adı deseni (grup/parti)",
        "design": "Deney tasarımı: her fotoğrafın grubu ve partisi",
        "design_help": "Grup = formülasyon, parti = bağımsız üretim tekrarı. İstatistik parti "
                       "ortalamaları üzerinden yapılır.",
        "run": "Analiz et", "running": "Analiz ediliyor", "images": "Fotoğraflar",
        "study": "Çalışma özeti ve istatistik", "n": "Kapsül", "iso": "İzole",
        "d": "Ort. eşdeğer çap", "sf": "Ort. SF (izole)", "pct": "SF < eşik",
        "exclude": "Dışlanacak kapsül numaraları (örn. 3, 17, 42)",
        "dl_xlsx": "Excel indir", "dl_png": "Kontur görüntüsünü indir",
        "dl_all": "Tüm sonuçları indir (zip)", "legend": "Mavi: izole, kırmızı: temas eden "
        "(sınırı algoritmayla kesildi; şekil istatistiğinde kullanılmaz).",
        "need_batches": "Gruplar arası karşılaştırma için en az 2 grup ve her grupta en az 2 "
                        "parti gerekir.",
        "scale_info": "Ölçek", "none": "Henüz fotoğraf yüklenmedi.",
        "about": "Yöntem ve kaynaklar",
    },
    "en": {
        "title": "Capsule Size and Sphericity Analysis",
        "intro": "Upload photographs of capsules on millimetre graph paper. The scale is detected "
                 "from the paper; diameter, sphericity factor (SF) and shape descriptors are "
                 "computed for every capsule.",
        "upload": "Upload photographs (JPG/PNG/TIFF)",
        "settings": "Settings", "scale": "Scale", "auto": "Automatic (graph paper)",
        "manual": "Manual (px/mm)", "ppm": "Pixels per mm", "sfthr": "SF threshold (spherical)",
        "adv": "Advanced", "thr": "Colour threshold (0 = automatic)", "mind": "Min diameter (mm)",
        "maxd": "Max diameter (mm, 0 = none)", "edge": "Exclude capsules cut by the border",
        "pattern": "File-name pattern (group/batch)",
        "design": "Experimental design: group and batch of each photo",
        "design_help": "Group = formulation, batch = independent production replicate. "
                       "Statistics use batch means.",
        "run": "Analyse", "running": "Analysing", "images": "Images",
        "study": "Study summary and statistics", "n": "Capsules", "iso": "Isolated",
        "d": "Mean eq. diameter", "sf": "Mean SF (isolated)", "pct": "SF < threshold",
        "exclude": "Capsule ids to exclude (e.g. 3, 17, 42)",
        "dl_xlsx": "Download Excel", "dl_png": "Download overlay image",
        "dl_all": "Download all results (zip)", "legend": "Blue: isolated, red: touching "
        "(boundary cut by the algorithm; not used for shape statistics).",
        "need_batches": "Group comparison needs at least 2 groups with at least 2 batches each.",
        "scale_info": "Scale", "none": "No images uploaded yet.",
        "about": "Method and references",
    },
}

ABOUT = """
* **Equivalent diameter** d = sqrt(4A/pi)
* **Sphericity factor** SF = (d_max - d_perp)/(d_max + d_perp); SF < 0.05 = spherical
  (Chan et al., 2009, *J. Colloid Interface Sci.* 338:63-72). Sphericity (%) = 100 (1 - SF).
* **Aspect ratio** Feret_max/Feret_min, **solidity** A/A_convex, **circularity** 4 pi A/P^2.
* Scale from graph paper (1/5/10 mm periodicity), corrected for mild camera tilt.
* Group comparison: one-way ANOVA + Tukey HSD on **batch means** (independent replicates).

Photo tips: camera perpendicular (tripod), no flash/HDR/digital zoom, original files
(not messaging-app copies), capsules not touching, scale reference at capsule height.
"""

st.set_page_config(page_title="capsule-analyzer", layout="wide")
lang = st.sidebar.radio("Dil / Language", ["tr", "en"], horizontal=True,
                        format_func=lambda x: "Türkçe" if x == "tr" else "English")
t = T[lang]

st.title(t["title"])
st.caption(f"capsule-analyzer {__version__}")
st.write(t["intro"])

# ---------------- sidebar settings ----------------
st.sidebar.header(t["settings"])
scale_mode = st.sidebar.radio(t["scale"], [t["auto"], t["manual"]])
ppm = None
if scale_mode == t["manual"]:
    ppm = st.sidebar.number_input(t["ppm"], min_value=1.0, value=12.5, step=0.1)
sf_thr = st.sidebar.number_input(t["sfthr"], min_value=0.0, max_value=0.5, value=0.05, step=0.01)
with st.sidebar.expander(t["adv"]):
    thr = st.number_input(t["thr"], min_value=0.0, value=0.0, step=1.0)
    mind = st.number_input(t["mind"], min_value=0.0, value=0.3, step=0.1)
    maxd = st.number_input(t["maxd"], min_value=0.0, value=0.0, step=0.5)
    excl_edge = st.checkbox(t["edge"], value=True)
    pattern = st.text_input(t["pattern"], value=DEFAULT_PATTERN)
params = SegParams(threshold=thr or None, min_diameter_mm=mind,
                   max_diameter_mm=maxd or None, exclude_edge=excl_edge)

files = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"],
                         accept_multiple_files=True)
if not files:
    st.info(t["none"])
    with st.expander(t["about"]):
        st.markdown(ABOUT)
    st.stop()

# ---------------- design table ----------------
st.subheader(t["design"])
st.caption(t["design_help"])
design0 = pd.DataFrame([{"image": f.name, **parse_name(Path(f.name).stem, pattern)} for f in files])
design0["group"] = design0["group"].fillna("G1")
design0["batch"] = design0["batch"].fillna(pd.Series([f"B{i+1}" for i in range(len(design0))]))
design = st.data_editor(design0, hide_index=True, disabled=["image"], width="stretch")


@st.cache_data(show_spinner=False)
def _analyze(data: bytes, name: str, ppm, params_tuple):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    p = SegParams(*params_tuple)
    r = analyze_image(img, px_per_mm=ppm, params=p, name=name)
    return r


params_tuple = (params.threshold, params.min_diameter_mm, params.max_diameter_mm,
                params.split_touching, params.min_solidity_single, params.exclude_edge)

if st.button(t["run"], type="primary") or "results" in st.session_state:
    results = {}
    prog = st.progress(0.0, text=t["running"])
    for i, f in enumerate(files):
        results[f.name] = _analyze(f.getvalue(), f.name, ppm, params_tuple)
        prog.progress((i + 1) / len(files), text=f"{t['running']}: {f.name}")
    prog.empty()
    st.session_state["results"] = True
else:
    st.stop()

# ---------------- per-image results ----------------
st.subheader(t["images"])
all_caps = []
tabs = st.tabs([f.name for f in files])
for tab, f in zip(tabs, files):
    r = results[f.name]
    row = design[design.image == f.name].iloc[0]
    with tab:
        excl_txt = st.text_input(t["exclude"], key=f"ex_{f.name}")
        excl = {int(x) for x in excl_txt.replace(";", ",").split(",") if x.strip().isdigit()}
        df = r.capsules[~r.capsules.id.isin(excl)].copy()
        iso = df[~df.touching]
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric(t["n"], len(df))
        c2.metric(t["iso"], len(iso))
        c3.metric(t["scale_info"], f"{r.scale.mean:.2f} px/mm")
        c4.metric(t["d"], f"{df.eq_diameter_mm.mean():.3f} mm" if len(df) else "-")
        c5.metric(t["sf"], f"{iso.SF.mean():.3f}" if len(iso) else "-")
        c6.metric(t["pct"], f"{100 * (iso.SF < sf_thr).mean():.0f} %" if len(iso) else "-")
        ov = overlay(r)
        st.image(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB), caption=t["legend"], width="stretch")
        col_a, col_b = st.columns([1, 1])
        with col_a:
            st.markdown("**Isolated / izole**")
            st.dataframe(summarize(iso, sf_thr).round(4), width="stretch")
        with col_b:
            st.pyplot(distribution_figure(df, "", sf_thr), clear_figure=True)
        st.dataframe(df.round(4), width="stretch", height=300)
        r_view = type(r)(name=r.name, image=r.image, scale=r.scale, seg=r.seg, capsules=df)
        buf = io.BytesIO()
        single_image_excel(r_view, buf, sf_thr)
        ok, png = cv2.imencode(".png", ov)
        d1, d2 = st.columns(2)
        d1.download_button(t["dl_xlsx"], buf.getvalue(), f"{Path(f.name).stem}_results.xlsx")
        d2.download_button(t["dl_png"], png.tobytes(), f"{Path(f.name).stem}_overlay.png")
        df.insert(0, "image", f.name)
        df.insert(1, "group", row.group)
        df.insert(2, "batch", row.batch)
        all_caps.append(df)

# ---------------- study level ----------------
caps = pd.concat(all_caps, ignore_index=True)
if len(files) > 1:
    st.subheader(t["study"])
    batches = batch_table(caps, sf_thr)
    st.dataframe(batches.round(4), width="stretch")
    sheets = {"Capsules": caps.round(4), "Batches": batches.round(4)}
    if batches.group.nunique() >= 2 and batches.groupby("group").size().min() >= 2:
        summ, pairs, txt = compare_groups(
            batches, ("eq_diameter_mm", "SF", f"pct_SF_below_{sf_thr:g}", "aspect_ratio"))
        st.dataframe(summ.round(4), width="stretch")
        st.code(txt)
        sheets["Group_summary"] = summ.round(5)
        sheets["Tukey_pairs"] = pairs.round(5)
    else:
        st.info(t["need_batches"])
    fig = distribution_figure(caps, "", sf_thr, "group")
    fig_png = fig_to_png(fig)
    st.image(fig_png)
    xbuf = io.BytesIO()
    to_excel(xbuf, sheets, circ_limit=pixel_circularity_limit(caps.diameter_px.median()))
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("results.xlsx", xbuf.getvalue())
        z.writestr("distributions.png", fig_png)
        z.writestr("capsules.csv", caps.to_csv(index=False))
        for f in files:
            ok, png = cv2.imencode(".png", overlay(results[f.name]))
            z.writestr(f"overlays/{Path(f.name).stem}_overlay.png", png.tobytes())
    st.download_button(t["dl_all"], zbuf.getvalue(), "capsule_results.zip", type="primary")
