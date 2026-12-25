"""RadiScan ML: Streamlit frontend. Run with `streamlit run app.py`."""
import hashlib
import warnings
from datetime import datetime
from html import escape
from io import BytesIO

import streamlit as st
from PIL import Image

from explain import highlight
from lung_predict import NotXray, predict_lungs, upright_8bit
from predict import DISCLAIMER

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
.stApp{background:#eef2f6;font-family:'IBM Plex Sans',system-ui,sans-serif}
header[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stToolbarActions"],[data-testid="stAppDeployButton"],#MainMenu,footer{display:none}
.block-container{max-width:1240px;padding-top:1.2rem;padding-bottom:2rem}
h1,h2,h3{font-family:'IBM Plex Sans',system-ui,sans-serif!important;color:#12324f;text-wrap:balance}
h1{font-size:22px!important;padding:6px 0 0!important}
h3{font-size:15px!important;text-transform:uppercase;letter-spacing:.04em;padding:0 0 4px!important}
.stApp p,.stApp li,.stApp label,.stApp button p{font-family:'IBM Plex Sans',system-ui,sans-serif}
.stApp .num,.stApp .num p{font-family:'IBM Plex Mono',ui-monospace,monospace}
[data-testid="stSidebarCollapsedControl"]{display:none}
section[data-testid="stSidebar"]{background:#12324f;border-right:1px solid #0c2338}
section[data-testid="stSidebar"] *{color:#dbe7f3}
section[data-testid="stSidebar"] button{justify-content:flex-start;min-height:40px;border-radius:4px;border:0;border-left:3px solid transparent;background:transparent}
section[data-testid="stSidebar"] button>div{justify-content:flex-start}
section[data-testid="stSidebar"] button[kind="primary"]{border-left-color:#64b5f6;background:#1d4a73}
[class*="st-key-card"]{background:#fff;border:1px solid #d3dce7;border-radius:6px;padding:16px;box-shadow:0 1px 2px rgba(18,50,79,.06)}
.st-key-card_viewer{background:#05080c;border-color:#05080c}
.st-key-card_viewer *{color:#cfd9e4}
.st-key-card_viewer [data-testid="stImage"]{display:flex;justify-content:center}
[data-testid="stImage"] img{border-radius:2px;max-height:600px;object-fit:contain}
[data-testid="stFileUploaderDropzone"]{background:#f5f8fc;border:1px dashed #8aa4c0;border-radius:4px}
.st-key-analyze button,.st-key-clear button,.st-key-report button{min-height:40px;border-radius:4px}
.st-key-analyze button{background:#1565c0!important;border:0!important;font-weight:600}
.st-key-analyze button p{color:#fff!important}
.st-key-analyze button:disabled{background:#8ea6c1!important}
section[data-testid="stSidebar"] .note,section[data-testid="stSidebar"] .note *{color:#6b4200}
.stApp p,.stApp li{font-size:14px;line-height:1.5}
.status span{display:block}
[data-testid="stTextInputRootElement"],[data-testid="stNumberInputContainer"],[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stTextAreaRootElement"]{border:1px solid #a9bbd0!important;border-radius:4px;background:#f5f8fc}
.topbar{display:flex;flex-wrap:wrap;gap:8px 16px;justify-content:space-between;align-items:center;background:#fff;border:1px solid #d3dce7;border-top:4px solid #1565c0;border-radius:6px;padding:10px 16px}
.brand{font-weight:700;color:#12324f;font-size:16px}
.tag{background:#fff4e0;border:1px solid #e0a54a;color:#7a4b00;border-radius:3px;padding:2px 10px;font-size:12px;font-weight:600}
.num{font-family:'IBM Plex Mono',ui-monospace,monospace;font-variant-numeric:tabular-nums}
.muted{color:#5b6b7f}
.info{width:100%;border-collapse:collapse;font-size:13px}
.info td{border:0;border-bottom:1px solid #e6ecf3;padding:6px 2px}
.info td:first-child{color:#5b6b7f;width:42%}
.info td:last-child{word-break:break-all}
.status{border-radius:4px;padding:12px 14px;border-left:6px solid;margin-bottom:12px}
.status b{display:block;font-size:19px}
.flag{background:#fdecea;border-color:#b3261e;color:#8c1d18}
.clear{background:#eef6f0;border-color:#2e7d4f;color:#1d5c37}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}
.tile{background:#fff;border:1px solid #d3dce7;border-radius:6px;padding:14px}
.big{font-size:24px;line-height:1.3;white-space:nowrap;color:#12324f}
.small{font-size:12px}
.note{border:1px solid #e0a54a;background:#fff8ea;color:#6b4200;border-radius:4px;padding:10px 14px;font-size:13px}
.track{height:8px;background:#e1e8f0;border-radius:2px}
.track>div{height:8px;border-radius:2px}
.between{display:flex;justify-content:space-between;gap:12px}
.bar-row{display:flex;flex-wrap:wrap;gap:4px 14px;align-items:center;margin-bottom:12px}
.matrix{display:grid;grid-template-columns:auto repeat(2,minmax(0,1fr));gap:4px;text-align:center;align-items:center}
.cell{border-radius:4px;padding:18px 4px;border:1px solid}
.good{background:#e3f0fc;border-color:#1565c0}
.bad{background:#fdf0dc;border-color:#c07a12}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 6px 0 14px}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.flow>div{border-top:3px solid #1565c0;padding-top:10px}
.scroll{overflow-x:auto}
.scroll table{width:100%;min-width:640px;font-size:12px;border-collapse:collapse;text-align:right}
.scroll th,.scroll td{padding:8px 5px;border:0;border-top:1px solid #e1e8f0;white-space:nowrap}
.scroll th:first-child,.scroll td:first-child{text-align:left}
.scroll tr.sel{background:#e3f0fc}
</style>
"""


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def header(title, subtitle):
    st.title(title, anchor=False)
    html(f"<p class='muted'>{subtitle}</p>")


def card(name):
    return st.container(key=f"card_{name}")


# ---------------------------------------------------------------- X-ray analysis
def decode(raw):
    """Validate uploaded bytes in memory and return a fully decoded Pillow image."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(BytesIO(raw)) as check:
            if check.format not in ("JPEG", "PNG"):
                raise ValueError("The file is not a JPEG or PNG image.")
            if getattr(check, "n_frames", 1) != 1:
                raise ValueError("Only single-frame images are supported.")
            check.verify()
        image = Image.open(BytesIO(raw))
        image.load()
    return upright_8bit(image)  # what is shown is what the model reads


def error_box(title, advice, exc):
    st.error(f"**{title}**\n\n{advice}")
    with st.expander("Technical detail"):
        st.text(str(exc))
    html("<p class='muted'>No prediction is shown when something fails.</p>")


BAD_IMAGE = ("This image could not be read",
             "Use a single-frame JPG, JPEG or PNG file that opens correctly, then upload it again.")


def score_text(value):  # never display a rounded 100% or 0%
    return ">99.9%" if value > 0.999 else "<0.1%" if value < 0.001 else f"{value:.1%}"


def reading(result):
    """Plain wording for the screen and the report."""
    title = "Pneumonia pattern flagged" if result["predicted_label"] == 1 else "No pneumonia pattern flagged"
    caution = "Automated screening aid. It can be wrong in both directions; a clinician must review the image."
    caution += " Trained on young children's X-rays: results for adults are unreliable."
    if not result["lungs_found"]:
        caution += " The lungs could not be located, so a standard lung area was used."
    return title, caution


def show_result(result):
    pneumonia = result["predicted_label"] == 1
    title, caution = reading(result)
    p = result["pneumonia_probability"]
    html(f"<div class='status {'flag' if pneumonia else 'clear'}'><b>{title}</b></div>"
         f"<div class='between'><span>Model score</span><span class='num'>{score_text(p)}</span></div>"
         f"<div class='track'><div style='width:{p:.2%};background:{'#b3261e' if pneumonia else '#2e7d4f'}'></div></div>"
         f"<p class='small muted' style='margin-top:12px'>{caution}</p>")


def report_text(study, result, notes):
    title, caution = reading(result)
    return "\n".join([
        "CHEST X-RAY SCREENING SUMMARY", "EDUCATIONAL PROTOTYPE - NOT FOR CLINICAL USE", "",
        *[f"{key}: {value}" for key, value in study.items()], "",
        f"Automated result: {title} (model score {score_text(result['pneumonia_probability'])})", caution, "",
        "Clinician's notes:", notes.strip() or "-", "",
        "Reviewed by: ______________________    Date: ____________", ""])


@st.cache_data(show_spinner=False, max_entries=8)
def highlighted(digest, pneumonia, _image):
    return highlight(_image, explain=pneumonia)


def show_highlight(image, digest, pneumonia):
    """The lung area the model saw and, for Pneumonia, what pushed it that way. Not a lesion detector."""
    try:
        with st.spinner("Marking the lung area…"):
            picture, stable = highlighted(digest, pneumonia, image)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        error_box("The picture could not be marked", "The result is unaffected.", exc)
        return
    st.image(picture, width="stretch")
    note = "Green outline: detected lung area."
    if pneumonia:
        note += " Red/yellow: areas that influenced the result. This is not a disease location."
        if not stable:
            note += " Marked spot is low-reliability."
    html(f"<p class='small'>{note}</p>")


def reset_upload():
    st.session_state.uploader_id += 1
    st.session_state.pop("prediction", None)


def patient_key():
    """Suffix for the patient boxes. It changes when the open X-ray is replaced or removed.

    New boxes, not emptied ones: the browser can send an emptied box's old text back.
    """
    study = st.session_state.uploader_id
    current = st.session_state.get(f"xray_{study}")
    current = current.file_id if current else None
    if st.session_state.get("file_id") not in (None, current):
        st.session_state.patient_no = st.session_state.get("patient_no", 0) + 1
    st.session_state.file_id = current
    return f"{study}_{st.session_state.get('patient_no', 0)}"


def analysis_page():
    header("Chest radiograph review", "Frontal chest X-ray, JPG or PNG. Nothing you enter is saved.")
    patient_id_key = patient_key()
    viewer_column, panel_column = st.columns([1.7, 1], gap="small")
    image = digest = problem = raw = None

    with viewer_column:
        with card("patient"):
            st.subheader("Patient", anchor=False)
            key = patient_id_key  # "Close study" or another X-ray starts these empty
            a, b, c = st.columns([2, 1, 1])
            patient = a.text_input("Patient ID", key=f"pid_{key}")
            age = b.number_input("Age", min_value=0, max_value=120, value=None, step=1, key=f"age_{key}")
            sex = c.selectbox("Sex", ["-", "Female", "Male", "Other"], key=f"sex_{key}")
        with card("upload"):
            upload = st.file_uploader("Open study", type=["jpg", "jpeg", "png"],
                                      key=f"xray_{st.session_state.uploader_id}")
            if upload is None:
                st.session_state.pop("prediction", None)
            else:
                raw = upload.getvalue()
                digest = hashlib.sha256(raw).hexdigest()
                try:
                    image = decode(raw)
                except NotXray as exc:
                    problem = ("This does not look like a chest X-ray", "Upload a frontal chest X-ray.", exc)
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
                        Image.DecompressionBombWarning) as exc:
                    problem = (*BAD_IMAGE, exc)
            a, b = st.columns(2)
            analyze = a.button("Run analysis", key="analyze", disabled=image is None, width="stretch")
            b.button("Close study", key="clear", on_click=reset_upload, width="stretch")
        viewer = card("viewer")

    study = {}
    if image is not None:
        if st.session_state.get("opened", ("", None))[0] != digest:
            st.session_state.opened = (digest, datetime.now())
        study = {"Patient ID": patient or "-", "Age / sex": f"{'-' if age is None else age} / {sex}", "File": upload.name, "Image size": f"{image.width} x {image.height} px",
                 "Opened": st.session_state.opened[1].strftime("%d %b %Y, %H:%M"), "Image ID": digest[:12]}

    with panel_column:
        with card("study"):
            st.subheader("Study information", anchor=False)
            if study:
                html("<table class='info'>" + "".join(
                    f"<tr><td>{key}</td><td>{escape(value)}</td></tr>" for key, value in study.items()) + "</table>")
            else:
                html("<p class='muted'>No study open.</p>")
        with card("result"):
            st.subheader("Screening result", anchor=False)
            if analyze:
                st.session_state.pop("prediction", None)
                try:
                    with st.spinner("Analysing…"):
                        st.session_state.prediction = (digest, predict_lungs(image))
                except ValueError as exc:
                    problem = (*BAD_IMAGE, exc)
                except (FileNotFoundError, RuntimeError) as exc:
                    problem = ("The model could not be used",
                               "Check that models/lung_model.pkl and models/lung_model.json exist "
                               "and match this project, then restart the app.", exc)
            stored = st.session_state.get("prediction")
            result = stored[1] if stored and stored[0] == digest and not problem else None
            if problem:
                error_box(*problem)
            elif result:
                show_result(result)
                notes = st.text_area("Clinician's notes", key=f"notes_{patient_id_key}")
                st.download_button("Download report", report_text(study, result, notes), file_name="radiscan_summary.txt",
                                   key="report", width="stretch")
            else:
                html("<p class='muted'>" + ("Study open. Select Run analysis." if image
                     else "Open a study to begin.") + "</p>")

    with viewer:
        if image is None:
            html("<p style='text-align:center;padding:150px 16px'>No image loaded</p>")
        elif result:
            original_tab, overlay_tab = st.tabs(["Image", "Analysis overlay"])
            with original_tab:
                st.image(image, width="stretch")
            with overlay_tab:
                show_highlight(image, digest, result["predicted_label"] == 1)
        else:
            st.image(image, width="stretch")

    html("<div class='note'>Educational prototype. Not a certified medical device and not for diagnosis.</div>")


# ---------------------------------------------------------------- Shell
def main():
    st.set_page_config(page_title="RadiScan", page_icon="🏥", layout="wide")
    html(CSS)
    st.session_state.setdefault("uploader_id", 0)
    html("<div class='topbar'><span class='brand'>✚ RadiScan &nbsp;|&nbsp; Chest Imaging</span>"
         f"<span class='muted small'>{datetime.now():%A, %d %B %Y}</span>"
         "<span class='tag'>EDUCATIONAL PROTOTYPE · NOT FOR CLINICAL USE</span></div>")
    analysis_page()


main()
