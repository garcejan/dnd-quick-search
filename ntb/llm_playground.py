import marimo

__generated_with = "0.0.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import marimo as mo
    from google import genai
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI, HumanMessage, SystemMessage, genai, mo, os


@app.cell
def _(mo):
    mo.md("""
    # LLM playground
    Set the parameters and prompt, then click **Run**.
    """)
    return


@app.cell
def _(mo, os):
    api_key = mo.ui.text(
        value=os.environ.get("GOOGLE_API_KEY", ""),
        kind="password",
        label="Google API key",
        full_width=True,
    )
    api_key
    return (api_key,)


@app.cell
def _(api_key, genai):
    FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite"]

    def list_chat_models(key):
        """Return model ids that support generateContent, or the fallback list."""
        if not key:
            return FALLBACK_MODELS, "no API key, using the fallback list"
        try:
            client = genai.Client(api_key=key)
            names = sorted(
                m.name.removeprefix("models/")
                for m in client.models.list()
                if "generateContent" in (m.supported_actions or [])
            )
            return (names or FALLBACK_MODELS), f"{len(names)} models from the API"
        except Exception as e:
            return FALLBACK_MODELS, f"couldn't list models ({e}), using the fallback list"

    available_models, models_source = list_chat_models(api_key.value)
    return available_models, models_source


@app.cell
def _(available_models, mo, models_source):
    default_model = "gemini-2.5-flash" if "gemini-2.5-flash" in available_models else available_models[0]
    model = mo.ui.dropdown(
        options=available_models,
        value=default_model,
        label="Model",
        searchable=True,
    )
    temperature = mo.ui.slider(0.0, 2.0, step=0.1, value=0.7, label="Temperature", show_value=True)
    max_tokens = mo.ui.number(start=1, stop=65536, step=64, value=1024, label="Max output tokens")
    top_p = mo.ui.slider(0.0, 1.0, step=0.05, value=0.95, label="Top-p", show_value=True)

    mo.vstack([
        mo.hstack([model, max_tokens]),
        mo.md(f"<small>{models_source}</small>"),
        mo.hstack([temperature, top_p]),
    ])
    return max_tokens, model, temperature, top_p


@app.cell
def _(mo):
    system_prompt = mo.ui.text_area(
        value="You are a helpful assistant for Dungeons & Dragons rules and lore. Answer concisely.",
        label="System prompt",
        full_width=True,
        rows=3,
    )
    user_prompt = mo.ui.text_area(
        value="How does grappling work in 5e?",
        label="User prompt",
        full_width=True,
        rows=6,
    )
    run = mo.ui.run_button(label="Run")

    mo.vstack([system_prompt, user_prompt, run])
    return run, system_prompt, user_prompt


@app.cell
def _(
    ChatGoogleGenerativeAI,
    api_key,
    max_tokens,
    model,
    mo,
    temperature,
    top_p,
):
    mo.stop(not api_key.value, mo.md("⚠️ Enter an API key or set `GOOGLE_API_KEY`."))

    llm = ChatGoogleGenerativeAI(
        model=model.value,
        google_api_key=api_key.value,
        temperature=temperature.value,
        max_output_tokens=max_tokens.value,
        top_p=top_p.value,
    )
    return (llm,)


@app.cell
def _(HumanMessage, SystemMessage, llm, mo, run, system_prompt, user_prompt):
    mo.stop(not run.value, mo.md("_Click **Run** to send the prompt._"))

    messages = []
    if system_prompt.value.strip():
        messages.append(SystemMessage(system_prompt.value))
    messages.append(HumanMessage(user_prompt.value))

    with mo.status.spinner("Calling model…"):
        response = llm.invoke(messages)

    mo.vstack([
        mo.md(response.text),
        mo.accordion({"Usage metadata": response.usage_metadata}),
    ])
    return (response,)


if __name__ == "__main__":
    app.run()
