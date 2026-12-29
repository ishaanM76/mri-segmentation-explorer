"""3D Brain Tumor MRI Segmentation Viewer.

Run with:  .venv/bin/python -m streamlit run app.py

This file only lays out the page. Loading and drawing live in src/mri_seg/viewer.py, and
results and text come from outputs/evaluation.json and docs/, so nothing is duplicated.
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from mri_seg import viewer as v

INK, MUTED, GRID = "#efefef", "#9c9c9c", "#303030"
FAIL_BELOW = 0.70
DISCLAIMER = ("<b>Exploratory research demonstration.</b> Not a medical device and not for diagnosis. "
              "These cases may overlap the model's training data, so scores may be inflated "
              "and are not independent validation.")

st.set_page_config("Brain Tumor MRI Segmentation Viewer", page_icon=":material/neurology:", layout="wide")
st.html(f"""<style>
.block-container {{padding-top: 2rem; padding-bottom: 6rem; max-width: 1400px;}}
.disclaimer {{position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000000; padding: .6rem 1.25rem;
  background: #2b2310; border-top: 1px solid #fbb315; color: #f5e6c0; font-size: .86rem; text-align: center;}}
.key {{display: flex; flex-wrap: wrap; gap: .3rem 1.25rem; color: {MUTED}; font-size: .9rem;}}
.key i {{display: inline-block; width: .75rem; height: .75rem; border-radius: 2px; margin-right: .45rem;}}
[data-testid="stImage"] img {{max-height: calc(100vh - 24.5rem); min-height: 260px; object-fit: contain; background: #000;}}
[data-testid="stSidebar"] {{padding-bottom: 3rem;}}
</style>
<div class="disclaimer" role="note">{DISCLAIMER}</div>""")


@st.cache_resource(show_spinner="Loading scans and saved prediction…", max_entries=6)
def get_case(case: str) -> v.CaseView:
    return v.load_case(case)


def base_chart(chart: alt.Chart, height: int) -> alt.Chart:
    """Shared quiet chart style: hairline grid, muted axis text, transparent background."""
    return (chart.properties(height=height, background="transparent").configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domainColor="#474747", tickColor="#474747", labelColor=MUTED,
                            titleColor=MUTED, titleFontWeight="normal", labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=INK, title=None, orient="top", labelFontSize=12))


def fmt(dice) -> str:
    return "undefined" if dice is None else f"{dice:.3f}"


def case_notes() -> dict[str, str]:
    """Failure write-ups from EVALUATION.md, keyed by case."""
    parts = v.doc_sections("EVALUATION.md")["Failures"].split("\n\n**BRATS_")[1:]
    return {"BRATS_" + p[:3]: "**BRATS_" + p for p in parts}


# ---------- Viewer ----------
@st.fragment
def viewer_tab(result: dict) -> None:
    case = result["case"]
    mode, seq = st.session_state.mode, st.session_state.sequence
    regions, opacity = st.session_state.regions, st.session_state.opacity / 100
    view = get_case(case)
    z = st.slider("Axial slice", 0, view.image.shape[3] - 1, v.start_slice(view), key=f"slice_{case}",
                  help="Starts at the slice with the most expert-labelled tumor core. Arrow keys move one slice.")
    panels = {"Side by side": [("Expert annotation", view.expert), ("Model prediction", view.predicted)],
              "Model prediction": [("Model prediction", view.predicted)], "MRI only": [("MRI", None)]}[mode]
    cols = st.columns(2) if len(panels) == 2 else st.columns([1, 3, 1])[1:2]
    for col, (title, masks) in zip(cols, panels):
        col.markdown(f"**{title}** · {seq}, slice {z}")
        col.image(v.render_slice(view, z, seq, masks, regions, opacity), width="stretch", output_format="PNG",
                  alt=f"{title} for {case}, {seq}, axial slice {z}")
    if mode != "MRI only":
        st.html('<div class="key">' + "".join(f'<span><i style="background:{v.REGION_COLORS[r]}"></i>{n}</span>'
                for r, n in v.REGION_NAMES.items() if r in regions) + "</div>")
    st.caption("Front of the head is at the top. Left and right have not been verified against the patient.")

    for col, r in zip(st.columns(3), v.REGION_NAMES):
        q = result["regions"][r]
        note = "Failure: none in expert label" if not q["label_voxels"] else (
            f"Failure: below {FAIL_BELOW:.2f}" if q["dice"] < FAIL_BELOW else f"{FAIL_BELOW:.2f} or above")
        col.metric(f"{v.REGION_NAMES[r]} Dice", fmt(q["dice"]), delta=note, delta_color="off", delta_arrow="off",
                   help="Overlap with the expert label for this whole 3D case. 1 is a perfect match.", border=True)

    st.subheader("Tumor area by slice")
    r = st.segmented_control("Region to plot", list(v.REGION_NAMES), default="WT", required=True,
                             format_func=v.REGION_NAMES.get, key="area_region")
    df = pd.concat(pd.DataFrame({"slice": range(view.image.shape[3]), "area": v.region_areas(m, r), "source": s})
                   for s, m in (("Expert", view.expert), ("Model", view.predicted)))
    hover = alt.selection_point(fields=["slice"], nearest=True, on="pointerover", empty=False)
    x = alt.X("slice:Q", title="Axial slice", scale=alt.Scale(domain=[0, view.image.shape[3] - 1], nice=False),
              axis=alt.Axis(grid=False, tickCount=8))
    y = alt.Y("area:Q", title="Area (cm²)", axis=alt.Axis(tickCount=4))
    color = alt.Color("source:N", scale=alt.Scale(domain=["Expert", "Model"], range=["#c2c2c2", v.REGION_COLORS[r]]))
    lines = alt.Chart(df).mark_line(strokeWidth=2, strokeJoin="round").encode(x, y, color)
    points = alt.Chart(df).mark_point(size=70, filled=True).encode(
        x, y, color, opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=["source:N", alt.Tooltip("slice:Q"), alt.Tooltip("area:Q", format=".1f", title="area (cm²)")]).add_params(hover)
    here = alt.Chart(pd.DataFrame({"slice": [z]})).mark_rule(color=INK, strokeWidth=1).encode(x="slice:Q")
    st.altair_chart(base_chart(lines + here + points, 200), width="stretch", theme=None,
                    alt=f"{v.REGION_NAMES[r]} area per slice, expert and model")
    st.caption("The vertical line marks the slice shown above.")
    if note := case_notes().get(case):
        with st.expander("Failure notes for this case", icon=":material/troubleshoot:", expanded=True):
            st.markdown(note)


# ---------- Evaluation ----------
def evaluation_tab(ev: dict) -> None:
    s = ev["summary"]; et4 = s["ET_only_cases_with_enhancing_label"]
    st.subheader("Six-case results")
    st.markdown("Five cases were picked for variety using the expert labels only, before any prediction was made. "
                "The averages describe these six cases, not the model's general accuracy.")
    tiles = [(f"{n} Dice", f"{s[r]['mean']:.3f}", f"± {s[r]['sd']:.3f} SD, n = {s[r]['n']}") for r, n in v.REGION_NAMES.items()]
    tiles += [("Inference time", f"{s['runtime_s']['mean']:.2f} s", "mean, Mac GPU"),
              ("Peak memory", f"{s['peak_memory_gb']['mean']:.1f} GB", "mean, Mac GPU")]
    for col, (label, value, sub) in zip(st.columns(5), tiles):
        col.metric(label, value, delta=sub, delta_color="off", delta_arrow="off", border=True)
    st.caption(f"Two cases have no enhancing tumor in the expert label, so any prediction there scores 0. Across the other "
               f"{et4['n']} cases, enhancing tumor Dice is {et4['mean']:.3f} ± {et4['sd']:.3f}.")

    df = pd.DataFrame([dict(case=c["case"], region=n, dice=c["regions"][r]["dice"], why=c["reason"])
                       for c in ev["cases"] for r, n in v.REGION_NAMES.items()])
    names = list(v.REGION_NAMES.values())
    dots = alt.Chart(df).mark_circle(size=130, stroke="#0f1113", strokeWidth=2, opacity=1).encode(
        x=alt.X("dice:Q", title="Dice (1 = perfect match)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=5, format=".1f")),
        y=alt.Y("case:N", title=None, sort=[c["case"] for c in ev["cases"]], axis=alt.Axis(grid=False, domain=False, ticks=False, labelPadding=14)),
        yOffset=alt.YOffset("region:N", sort=names, scale=alt.Scale(paddingOuter=1)),
        color=alt.Color("region:N", scale=alt.Scale(domain=names, range=[v.REGION_COLORS[r] for r in v.REGION_NAMES])),
        tooltip=[alt.Tooltip("case:N"), alt.Tooltip("why:N", title="chosen for"), alt.Tooltip("region:N"), alt.Tooltip("dice:Q", format=".3f")])
    limit = pd.DataFrame({"dice": [FAIL_BELOW], "t": [f"Failure below {FAIL_BELOW:.2f}"]})
    rule = alt.Chart(limit).mark_rule(color=MUTED, strokeDash=[6, 4], strokeWidth=1.5).encode(x="dice:Q")
    text = alt.Chart(limit).mark_text(color=MUTED, align="right", dx=-6, y=8, fontSize=12).encode(x="dice:Q", text="t:N")
    st.altair_chart(base_chart(rule + text + dots, 340), width="stretch", theme=None, alt="Dice by case and region")

    table = pd.DataFrame([{"Case": c["case"], "Chosen for": c["reason"].capitalize(),
                           **{n: c["regions"][r]["dice"] for r, n in v.REGION_NAMES.items()},
                           "Time (s)": c["runtime_s"], "Memory (GB)": c["peak_memory_gb"],
                           "Failed": ", ".join(c["failures"]) or "None"} for c in ev["cases"]])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        **{n: st.column_config.NumberColumn(n, format="%.3f", help="Dice for the whole 3D case") for n in names},
        "Time (s)": st.column_config.NumberColumn(format="%.2f"), "Memory (GB)": st.column_config.NumberColumn(format="%.2f")})

    st.caption("Region columns show Dice. WT = whole tumor, TC = tumor core, ET = enhancing tumor. "
               "A region failed if Dice was below 0.70 or if enhancing tumor was predicted where the label has none.")

    doc = v.doc_sections("EVALUATION.md")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Failure cases"); st.markdown(doc["Failures"])
    with right:
        st.subheader("Where the model struggles"); st.markdown(doc["Where the model struggles"])


# ---------- Documentation ----------
def documentation_tab() -> None:
    lim, val, ev = (v.doc_sections(f) for f in ("LIMITATIONS.md", "VALIDATION.md", "EVALUATION.md"))
    st.subheader("About this project")
    st.markdown("This viewer shows saved predictions from MONAI's pretrained `brats_mri_segmentation` model, a 3D "
                "SegResNet, next to expert annotations. The model was not retrained or fine-tuned.\n\n" + lim["What this project shows"])
    for title, body in [("Model limits", lim["Model"]),
                        ("Preprocessing", val["Preprocessing expected by the model"]),
                        ("Channel order and labels", val["Channel order and labels"]),
                        ("How the cases were evaluated", ev["Method"]),
                        ("Dataset limits", lim["Dataset"]),
                        ("Possible overlap with training data", lim["Do BraTS 2018 and Decathlon Task01 share patients?"]),
                        ("What clinical validation would need", lim["What clinical validation would need"]),
                        ("Sources, attribution and licenses", lim["Sources and licenses"])]:
        with st.expander(title, expanded=title in ("Model limits", "Sources, attribution and licenses")):
            st.markdown(body)


# ---------- Page ----------
try:
    evaluation = v.load_evaluation()
except FileNotFoundError as e:
    st.error(f"Missing `{Path(e.filename).name}`. Run the six-case evaluation steps in README.md first.")
    st.stop()
results = {c["case"]: c for c in evaluation["cases"]}

with st.sidebar:
    st.header("Case")
    selected = st.selectbox("Evaluated case", list(results), key="case",
                            format_func=lambda c: f"{c} · {results[c]['reason']}")
    chosen = results[selected]
    st.header("Display")
    st.segmented_control("MRI sequence", list(v.SEQUENCES), default="FLAIR", required=True, key="sequence", width="stretch")
    st.radio("View", ["Side by side", "Model prediction", "MRI only"], key="mode")
    scan_only = st.session_state.mode == "MRI only"
    st.pills("Regions", list(v.REGION_NAMES), selection_mode="multi", default=list(v.REGION_NAMES),
             format_func=v.REGION_NAMES.get, key="regions", disabled=scan_only)
    st.slider("Overlay opacity", 0, 100, 30, 5, format="%d%%", key="opacity", disabled=scan_only)
    st.header("Tumor volume (mL)")
    ml = lambda n: f"{n / 1000:.1f}"
    st.dataframe(pd.DataFrame([{"Region": n, "Expert": ml(chosen["regions"][r]["label_voxels"]),
                                "Model": ml(chosen["regions"][r]["predicted_voxels"])} for r, n in v.REGION_NAMES.items()]),
                 hide_index=True)
    st.caption("Model: MONAI SegResNet, pretrained on BraTS 2018. Data: Medical Segmentation Decathlon Task01, CC-BY-SA 4.0.")

st.title("3D Brain Tumor MRI Segmentation Viewer")
tab_view, tab_eval, tab_docs = st.tabs(["Viewer", "Evaluation", "Documentation"])
with tab_view:
    if missing := v.missing_files(selected):
        st.error("Missing files for this case: " + ", ".join(f"`{p.relative_to(v.ROOT)}`" for p in missing)
                 + ". Follow the steps in README.md to create them.")
    else:
        viewer_tab(chosen)
with tab_eval:
    evaluation_tab(evaluation)
with tab_docs:
    documentation_tab()
