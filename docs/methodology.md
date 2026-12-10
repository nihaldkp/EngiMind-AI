# Methodology

1. Inspect the workspace and create a modular structure.
2. Configure dependencies and environment variables.
3. Initialize SQLite and domain-specific history operations.
4. Build a shared AI engine that requires Gemini for every AI-generated response.
5. Implement specialized prompt templates and feature logic.
6. Integrate Streamlit pages and session state.
7. Add validation and downloadable outputs.
8. Test pure logic and database behavior with mocks and temporary databases.
9. Run the application headlessly and verify startup and module imports.

`AI_PROVIDER` is fixed to `gemini`. All prompts pass through the shared AI engine
to the official Gemini SDK provider, which applies the configured timeout and
surfaces API errors directly.
