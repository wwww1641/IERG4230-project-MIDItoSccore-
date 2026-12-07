"""Streamlit app: Audio -> MIDI -> Sheet Music (Automatic Music Transcription).

Run:
    streamlit run application/app/app.py

The app adds the Group01 root to sys.path so ``source_code`` is importable.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# make source_code importable (Group01/ is two parents up from this file)
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import streamlit as st

from source_code.utils import (
    load_audio, save_audio, synthesize_audio_from_midi,
    TARGET_SR, N_PITCHES,
)
from source_code.visualization import (
    plot_waveform, plot_spectrogram, plot_mel, plot_piano_roll_comparison,
    plot_onset_heatmap, plot_latency_breakdown, set_style,
)
from source_code.preprocessing import FRAME_FPS


# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="AMT — Audio to Sheet Music", layout="wide",
                   page_icon=":musical_keyboard:")
set_style("dark" if st.get_option("theme.base") == "dark" else "light")

st.markdown(
    """
    # :musical_keyboard: 自动音乐转录 · Audio → MIDI → 乐谱
    **IERG4320 / IEMS5726A Course Project** · 上传或录制钢琴音频，
    自动转录为 MIDI 并渲染成五线谱。
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Sidebar — settings
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("设置 / Settings")

    # Baseline probability head saturates near 0.13 (trained on ~54 segments,
    # 1.6% active frames), so its threshold must be low (~0.10) to emit notes.
    # Basic Pitch outputs confident probabilities and keeps 0.4. Reset both
    # sliders when the backend changes so a stale 0.40 never kills baseline.
    def _reset_thresholds():
        _d = 0.4 if st.session_state["backend_radio"].startswith("pretrained") else 0.10
        st.session_state["onset_slider"] = _d
        st.session_state["frame_slider"] = _d

    backend = st.radio("转录模型 backend", ["pretrained (Basic Pitch)", "baseline (trained CNN)"],
                       key="backend_radio", on_change=_reset_thresholds,
                       help="预训练模型质量高、速度快；baseline 是本项目从零训练的 CNN。")
    use_pretrained = backend.startswith("pretrained")
    default_thresh = 0.4 if use_pretrained else 0.10
    onset_thresh = st.slider("Onset 阈值", 0.01, 0.9, default_thresh, 0.01, key="onset_slider")
    frame_thresh = st.slider("Frame 阈值", 0.01, 0.9, default_thresh, 0.01, key="frame_slider")
    ckpt = st.text_input("Baseline checkpoint 路径（可选）",
                         value=str(ROOT / "models" / "amt-cnn-baseline" / "model.pt"))
    st.markdown("---")
    st.caption("模型不打包在提交中，首次使用预训练模型会自动下载权重。")

# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
st.subheader("1 · 输入音频")
col1, col2, col3 = st.columns(3)
input_audio = None
input_sr = None

with col1:
    uploaded = st.file_uploader("上传音频文件", type=["wav", "mp3", "flac", "ogg"])
    if uploaded is not None:
        tmp = tempfile.NamedTemporaryFile(suffix="." + uploaded.name.split(".")[-1], delete=False)
        tmp.write(uploaded.read()); tmp.close()
        y, sr = load_audio(tmp.name, sr=TARGET_SR)
        input_audio, input_sr = y, sr

with col2:
    if st.button("使用示例音频（合成）"):
        with st.spinner("生成示例音频..."):
            mid_tmp = tempfile.NamedTemporaryFile(suffix=".mid", delete=False)
            mid_tmp.close()
            # a short C-major arpeggio + chord
            notes = []
            t = 0.0
            for p in [60, 64, 67, 72, 76, 72, 67, 64]:
                notes.append((p, t, t + 0.4, 90)); t += 0.4
            notes.append((60, t, t + 1.5, 90))
            notes.append((64, t, t + 1.5, 85))
            notes.append((67, t, t + 1.5, 85))
            notes.append((72, t, t + 1.5, 80))

            import pretty_midi
            pm = pretty_midi.PrettyMIDI()
            piano = pretty_midi.Instrument(program=0)
            for pitch, start, end, velocity in notes:
                piano.notes.append(pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end))
            pm.instruments.append(piano)
            pm.write(mid_tmp.name)
            
            y, sr = synthesize_audio_from_midi(mid_tmp.name, sr=TARGET_SR)
            input_audio, input_sr = y, sr
            st.session_state["example_midi"] = mid_tmp.name

with col3:
    st.info("麦克风录音：可在本地用 `streamlit-webrtc`，部分环境受限。建议用上传/示例。")

if input_audio is not None:
    st.audio(save_audio(input_audio, input_sr, tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name),
             format="audio/wav")
    c1, c2 = st.columns(2)
    with c1:
        st.pyplot(plot_waveform(input_audio, input_sr, "Input waveform"))
    with c2:
        st.pyplot(plot_spectrogram(input_audio, input_sr, "Input STFT"))

# --------------------------------------------------------------------------- #
# Run pipeline
# --------------------------------------------------------------------------- #
if input_audio is not None:
    st.subheader("2 · 转录结果")
    if st.button(":rocket: 开始转录 Transcribe", type="primary"):
        from source_code.training.pipeline import build_pipeline
        kwargs = dict(onset_thresh=onset_thresh, frame_thresh=frame_thresh)
        if not use_pretrained and ckpt:
            kwargs["baseline_ckpt"] = ckpt
        pipe = build_pipeline(backend="pretrained" if use_pretrained else "baseline", **kwargs)
        with st.spinner("运行转录管线..."):
            res = pipe.run(input_audio, input_sr, render_sheet=True)

        # timings
        t = res.timings
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("预处理", f"{t['preprocess']:.2f}s")
        m2.metric("转录", f"{t['transcribe']:.2f}s")
        m3.metric("MIDI", f"{t['midi']:.2f}s")
        m4.metric("总延迟", f"{t['total']:.2f}s")

        # mel + onset
        left, right = st.columns(2)
        with left:
            st.pyplot(plot_mel(res.mel, "Log-Mel spectrogram (model input)"))
        with right:
            st.pyplot(plot_onset_heatmap(res.onset_prob, "Onset activation"))

        # piano roll vs GT if we have the example midi
        if "example_midi" in st.session_state:
            from source_code.utils import midi_to_piano_roll
            ref = midi_to_piano_roll(st.session_state["example_midi"], fps=FRAME_FPS, velocity=False)
            st.pyplot(plot_piano_roll_comparison(ref, res.piano_roll))
        else:
            st.pyplot(plot_onset_heatmap(res.frame_prob, "Frame activation (predicted notes)"))

        # outputs
        st.subheader("3 · 输出 MIDI / 乐谱")
        oc1, oc2, oc3 = st.columns(3)
        with oc1:
            with open(res.midi_path, "rb") as f:
                st.download_button(":arrow_down: 下载 MIDI", f.read(),
                                   file_name="transcription.mid", mime="audio/midi")
            st.caption(f"识别音符数: **{res.n_notes}**")
        with oc2:
            _png_files = [Path(p) for p in list(res.staff_pngs) + list(res.jianpu_pngs)
                          if Path(p).exists()]
            if _png_files:
                import io, zipfile
                _buf = io.BytesIO()
                with zipfile.ZipFile(_buf, "w", zipfile.ZIP_DEFLATED) as _zf:
                    for _p in _png_files:
                        _zf.write(_p, arcname=_p.name)
                st.download_button(":arrow_down: 下载乐谱 PNG（全部，ZIP）", _buf.getvalue(),
                                   file_name="score_pngs.zip", mime="application/zip")
                st.caption(f"共 {len(_png_files)} 张 PNG "
                           f"（五线谱 {len(res.staff_pngs)} / 简谱 {len(res.jianpu_pngs)}）")
        with oc3:
            st.pyplot(plot_latency_breakdown(t))

        _has_staff = any(Path(p).exists() for p in res.staff_pngs)
        _has_jianpu = any(Path(p).exists() for p in res.jianpu_pngs)
        if _has_staff and _has_jianpu:
            _render_status = "五线谱 + 简谱均已生成"
        elif _has_jianpu:
            _render_status = "五线谱渲染不可用，已生成简谱"
        elif _has_staff:
            _render_status = "简谱渲染不可用，已生成五线谱"
        else:
            _render_status = ("未识别到音符，无谱可渲染"
                              if res.n_notes == 0 else "PNG 渲染不可用（请检查依赖安装）")
        st.caption(f"乐谱渲染引擎: `{res.render_engine}`  ·  {_render_status}")

        # staff (五线谱)
        if res.staff_pngs:
            st.markdown("#### 五线谱 Staff notation")
            for i, p in enumerate(res.staff_pngs):
                if Path(p).exists():
                    st.image(p, use_container_width=True)
                    with open(p, "rb") as f:
                        st.download_button(f":arrow_down: 下载五线谱 PNG · 第 {i+1} 页", f.read(),
                                           file_name=Path(p).name, mime="image/png",
                                           key=f"dl_staff_{i}")
        # jianpu (简谱)
        if res.jianpu_pngs:
            st.markdown("#### 简谱 Jianpu (numbered notation)")
            for i, p in enumerate(res.jianpu_pngs):
                if Path(p).exists():
                    st.image(p, use_container_width=True)
                    with open(p, "rb") as f:
                        st.download_button(f":arrow_down: 下载简谱 PNG · 第 {i+1} 页", f.read(),
                                           file_name=Path(p).name, mime="image/png",
                                           key=f"dl_jianpu_{i}")

        if not _has_staff and not _has_jianpu:
            if res.n_notes == 0:
                st.warning(
                    f"**转录结果为 0 个音符**，所以没有可渲染的乐谱。这不是依赖问题。"
                    f"最可能的原因是阈值过高——当前 backend `{backend}` 的 "
                    f"Onset={onset_thresh:.2f} / Frame={frame_thresh:.2f}。"
                    + ("baseline (trained CNN) 的输出概率偏低，建议把两个阈值降到 **0.10** 左右再转录。"
                       if not use_pretrained else
                       "建议把阈值降到 0.20–0.30 再转录，或换用「使用示例音频」重试。")
                )
            else:
                st.warning(
                    f"识别到 {res.n_notes} 个音符，但 PNG 乐谱未生成。请安装依赖："
                    "`pip install -r source_code/requirements.txt`"
                    "（五线谱需要 verovio + svglib/reportlab/pymupdf，无需浏览器；简谱仅需 Pillow）。"
                )

        st.session_state["last_result"] = res
else:
    st.info("请上传音频、或点击「使用示例音频」开始。")

st.markdown("---")
st.caption("Data: MAESTRO v3.0.0 (CC BY-NC-SA 4.0) · Models: Spotify Basic Pitch (Apache-2.0) "
           "+ from-scratch CNN · Pipeline: librosa → log-mel → CNN/onset-frame → MIDI → "
           "score_render (Verovio+svglib / Pillow)")
