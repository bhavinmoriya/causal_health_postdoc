from __future__ import annotations

import os

import gradio as gr
import plotly.express as px
import plotly.graph_objects as go

from causal_health_postdoc.analysis import run_experiment


def _format_summary(result: dict[str, object]) -> str:
    uncertainty = result["uncertainty"]
    overlap = result["overlap"]
    return (
        f"{result['adjustment']}\n\n"
        f"Estimated ATE: {uncertainty['mean']:.3f} "
        f"(95% bootstrap interval {uncertainty['lower']:.3f} to {uncertainty['upper']:.3f}).\n"
        f"Propensity overlap: p05={overlap['p05']:.2f}, median={overlap['median']:.2f}, p95={overlap['p95']:.2f}.\n"
        f"Interpretation: negative ATE means treatment lowers outcome risk in this simulation."
    )


def _effect_plot(result: dict[str, object]) -> go.Figure:
    summary = result["summary"].to_pandas()
    rows = summary[summary["metric"].isin(["naive_risk_difference", "ipw_ate"])]
    fig = px.bar(
        rows,
        x="metric",
        y="value",
        color="metric",
        labels={"metric": "", "value": "Risk difference"},
        title="Naive association vs adjusted causal estimate",
    )
    fig.update_layout(showlegend=False, height=360, margin=dict(l=40, r=20, t=60, b=40))
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    return fig


def _diagnostic_plot(result: dict[str, object]) -> go.Figure:
    smd = result["smd"].to_pandas()
    fig = px.bar(
        smd,
        x="abs_smd",
        y="feature",
        orientation="h",
        labels={"abs_smd": "|standardized mean difference|", "feature": ""},
        title="Treatment imbalance before adjustment",
    )
    fig.add_vline(x=0.1, line_dash="dash", line_color="firebrick")
    fig.update_layout(height=360, margin=dict(l=80, r=20, t=60, b=40))
    return fig


def _shift_plot(result: dict[str, object]) -> go.Figure:
    shift = result["shift"].to_pandas()
    fig = px.bar(
        shift,
        x="standardized_shift",
        y="feature",
        orientation="h",
        labels={"standardized_shift": "Target shift in source SDs", "feature": ""},
        title="Deployment cohort distribution shift",
    )
    fig.add_vline(x=0, line_color="black")
    fig.update_layout(height=360, margin=dict(l=80, r=20, t=60, b=40))
    return fig


def run_app(
    n: int,
    confounding_strength: float,
    treatment_effect: float,
    selection_bias: float,
    target_shift: float,
    n_bootstrap: int,
    seed: int,
):
    result = run_experiment(
        n=n,
        seed=seed,
        confounding_strength=confounding_strength,
        treatment_effect=treatment_effect,
        selection_bias=selection_bias,
        target_shift=target_shift,
        n_bootstrap=n_bootstrap,
    )
    return (
        _format_summary(result),
        result["summary"].to_pandas(),
        result["smd"].to_pandas(),
        result["shift"].to_pandas(),
        _effect_plot(result),
        _diagnostic_plot(result),
        _shift_plot(result),
        result["observed"].head(20).to_pandas(),
    )


with gr.Blocks(title="Causal Health Postdoc Demo") as demo:
    gr.Markdown("# Causal AI for Health: Robust Treatment Effect Demo")
    gr.Markdown(
        "Synthetic multimodal biomedical cohort, expert-DAG adjustment, IPW causal effect, "
        "bootstrap uncertainty, selection bias, and deployment shift diagnostics."
    )

    with gr.Row():
        with gr.Column(scale=1):
            n = gr.Slider(600, 8000, value=2500, step=100, label="Cohort size")
            confounding_strength = gr.Slider(0.0, 2.0, value=0.9, step=0.05, label="Confounding strength")
            treatment_effect = gr.Slider(-1.5, 1.0, value=-0.45, step=0.05, label="True log-odds treatment effect")
            selection_bias = gr.Slider(0.0, 1.5, value=0.55, step=0.05, label="Selection bias")
            target_shift = gr.Slider(-1.5, 1.5, value=0.6, step=0.05, label="Target cohort shift")
            n_bootstrap = gr.Slider(20, 300, value=120, step=10, label="Bootstrap draws")
            seed = gr.Number(value=7, precision=0, label="Random seed")
            run = gr.Button("Run causal analysis", variant="primary")
        with gr.Column(scale=2):
            narrative = gr.Textbox(label="Causal readout", lines=6)
            effect_plot = gr.Plot(label="Effect estimate")

    with gr.Tabs():
        with gr.Tab("Diagnostics"):
            with gr.Row():
                diagnostic_plot = gr.Plot(label="Imbalance")
                shift_plot = gr.Plot(label="Shift")
        with gr.Tab("Tables"):
            summary = gr.Dataframe(label="Summary metrics")
            smd = gr.Dataframe(label="Confounder imbalance")
            shift = gr.Dataframe(label="Target shift")
        with gr.Tab("Sample"):
            sample = gr.Dataframe(label="Observed sample preview")

    run.click(
        run_app,
        inputs=[n, confounding_strength, treatment_effect, selection_bias, target_shift, n_bootstrap, seed],
        outputs=[narrative, summary, smd, shift, effect_plot, diagnostic_plot, shift_plot, sample],
    )

    demo.load(
        run_app,
        inputs=[n, confounding_strength, treatment_effect, selection_bias, target_shift, n_bootstrap, seed],
        outputs=[narrative, summary, smd, shift, effect_plot, diagnostic_plot, shift_plot, sample],
    )


if __name__ == "__main__":
    port = int(os.getenv("GRADIO_SERVER_PORT", "8088"))
    demo.launch(server_name="127.0.0.1", server_port=port)
