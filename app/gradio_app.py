from causal_health_postdoc.gradio_app import demo


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=8088)
