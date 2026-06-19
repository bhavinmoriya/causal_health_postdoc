from __future__ import annotations

import os

from causal_health_postdoc.gradio_app import demo


def main() -> None:
    port = int(os.getenv("GRADIO_SERVER_PORT", "8088"))
    demo.launch(server_name="127.0.0.1", server_port=port)
