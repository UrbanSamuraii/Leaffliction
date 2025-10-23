import os
import streamlit as st


def main() -> None:
    print("Hello from leaffliction!")
    read_markdown_file()


def read_markdown_file():
    markdown_path = os.path.join(os.path.dirname(__file__), "../README.md")
    with open(markdown_path, "r") as f:
        return f.read()


intro_markdown = read_markdown_file()
st.markdown(intro_markdown, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
