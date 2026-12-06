"""About page (SPEC §16)."""

from __future__ import annotations

import streamlit as st


def render_about_page(api_url: str, api_online: bool) -> None:
    """Render architecture overview and link to FastAPI OpenAPI docs."""
    st.header("About BondEngine")
    if not api_online:
        st.warning("API is unreachable. Start the API with `make api`")

    st.markdown(
        """
### Layered Architecture

```text
  Streamlit UI (src/bondengine_ui/)
        │   HTTP / JSON via httpx (no local financial math)
        ▼
  FastAPI Service (src/bondengine_api/)
        │   Threadpool routes + OpenAPI /docs + 413/422 error mapping
        ▼
  Core Engine (src/bondengine/)
        └── Frozen Pydantic v2 models, 7 day-counts, schedules,
            safeguarded Newton/bisection, NumPy reduceat batch pricer
```

### Interactive API Documentation

- **Swagger UI (`/docs`):** [{api_url}/docs]({api_url}/docs)
- **OpenAPI JSON:** [{api_url}/openapi.json]({api_url}/openapi.json)
""".format(api_url=api_url)
    )
