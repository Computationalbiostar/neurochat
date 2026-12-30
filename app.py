"""Web page for NeuroChat (Gradio)."""
import gradio as gr
import numpy as np
from PIL import Image

EXAMPLES = ["What does the scan show?", "What does this type of tumour usually look like on MRI?",
            "What symptoms can a pituitary tumour cause?", "How are meningiomas usually treated?"]


def draw(scan):
    """Greyscale scan with the predicted outline in orange."""
    rgb = np.repeat(scan["grey"][..., None], 3, 2).copy()
    if scan["status"] == "ok":
        m = scan["mask"]
        inner = m.copy()
        for axis in (0, 1):
            for step in (-2, 2): inner &= np.roll(m, step, axis)
        rgb[m & ~inner] = (255, 140, 0)
    return Image.fromarray(rgb).resize((512, 512), Image.BILINEAR)


def build_app(reader, chat):
    def analyse(image):
        if image is None: return None, "Upload a scan first.", None
        scan = reader.read(image)
        return draw(scan), chat.describe_scan(scan), scan

    def ask(question, history, scan):
        if not question or not question.strip(): return "", history
        reply, _ = chat.answer(question.strip(), scan)
        return "", history + [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]

    with gr.Blocks(title="NeuroChat") as demo:
        gr.Markdown("# NeuroChat\nAsk about a brain MRI slice and what published research says. "
                    "**Research demo, not medical advice.** Use only public example scans, never a real patient's.")
        scan = gr.State(None)
        with gr.Row():
            with gr.Column(scale=2):
                image = gr.Image(type="pil", label="Contrast-enhanced T1 MRI slice", height=300)
                button = gr.Button("Analyse scan", variant="primary")
                outline = gr.Image(label="Predicted tumour outline", height=300, interactive=False)
                result = gr.Markdown()
            with gr.Column(scale=3):
                bot = gr.Chatbot(label="Chat", height=560)
                box = gr.Textbox(label="Your question", placeholder="Ask about brain tumours or this scan")
                with gr.Row():
                    send = gr.Button("Send", variant="primary"); clear = gr.Button("Clear chat")
                gr.Examples(EXAMPLES, inputs=box)
        button.click(analyse, image, [outline, result, scan])
        image.change(lambda: (None, "", None), None, [outline, result, scan])
        send.click(ask, [box, bot, scan], [box, bot]); box.submit(ask, [box, bot, scan], [box, bot])
        clear.click(lambda: [], None, bot)
    return demo
