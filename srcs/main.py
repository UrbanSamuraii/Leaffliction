import re
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"

IMG_PATTERN = re.compile(r'!\[(.*?)\]\((.*?)\)')


def render_md_with_local_images(md_text: str, base_dir: Path):
    pos = 0
    for m in IMG_PATTERN.finditer(md_text):
        st.markdown(md_text[pos:m.start()], unsafe_allow_html=True)

        alt = m.group(1)
        src = m.group(2)

        if not src.lower().startswith(("http://", "https://")):
            img_path = (base_dir / src).resolve()
            st.image(str(img_path), caption=alt, width="content")
        else:
            st.markdown(md_text[m.start():m.end()], unsafe_allow_html=True)

        pos = m.end()

    st.markdown(md_text[pos:], unsafe_allow_html=True)


def read_markdown_file(p: Path) -> str:
    return p.read_text(encoding="utf-8")


md = read_markdown_file(README)
render_md_with_local_images(md, ROOT)
