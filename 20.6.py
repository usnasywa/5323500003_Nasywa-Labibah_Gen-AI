import random
import pandas as pd


def demo_metrics() -> tuple[list[float], list[float]]:
    rng = random.Random(42)
    return ([max(1, rng.gauss(450, 80)) for _ in range(200)], [max(0, rng.gauss(.004, .001)) for _ in range(200)])


def streamlit_app() -> None:
    import streamlit as st

    latencies, costs = demo_metrics()
    st.set_page_config(page_title="GenAI Metrics", layout="wide")
    st.title("GenAI System Metrics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Requests", "1,420")
    c2.metric("Average latency", f"{sum(latencies)/len(latencies):.0f} ms")
    c3.metric("Average cost", f"${sum(costs)/len(costs):.5f}")
    st.bar_chart(pd.DataFrame({"latency_ms": latencies}))
    st.line_chart(pd.DataFrame({"rolling_cost": pd.Series(costs).rolling(20).mean()}))


def cli_demo() -> None:
    latencies, costs = demo_metrics()
    ordered = sorted(latencies)
    print("=== GenAI Metrics Dashboard Data ===")
    print("Requests:          1,420")
    print(f"Samples:           {len(latencies)}")
    print(f"Average latency:   {sum(latencies)/len(latencies):.0f} ms")
    print(f"P95 latency:       {ordered[int(len(ordered) * .95) - 1]:.0f} ms")
    print(f"Average cost:      ${sum(costs)/len(costs):.5f}")
    print("Dashboard datasets: latency histogram + rolling cost")


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True):
        streamlit_app()
    else:
        cli_demo()
