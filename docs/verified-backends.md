# Verified tracing backends

TinyHarness sends traces as OTLP/HTTP JSON. The same exporter was checked against
Langfuse Cloud, Jaeger 2.23, and MLflow 3.19. Other collectors can receive traces
when they accept the same transport and encoding. How each backend displays
input, output, and usage depends on its attribute mapping.

Start with a configured [model provider](configuration.md). The examples use
synthetic prompts. Metadata contains status, timing, token counts, and provider
cost when available. Conversation adds the question and answer. Full also adds
model and tool payloads. Use a trusted collector for either content mode.
[Capture settings](configuration.md#choose-what-leaves-your-machine)

## Langfuse Cloud

1. Open the project's **Settings → API Keys**. Use the cloud URL for your
   region and the project's public and secret keys.
2. Connect once and select **Conversation** at the capture prompt.

   ```sh
   tinyharness trace connect langfuse
   ```

3. Make a normal request from a folder with synthetic test files.

   ```sh
   TH_TASK=backend-check tinyharness -p "Use Glob to count files matching test_*.py. Return the count."
   ```

In **Tracing**, open the trace and select its agent observation to see the
question and answer. **Session** groups turns before and after resume. The
**Trace Name** filter can isolate **Prompt suggestion** calls. The trace
wrapper can show empty previews because Langfuse v4 reads input and output
from observations. [Langfuse's OTLP mapping](https://langfuse.com/integrations/native/opentelemetry/migration-to-v4)

![Langfuse shows a synthetic question and answer on the TinyHarness agent observation, with model calls and a Glob tool in the tree](evidence/tracing-langfuse.jpg)

The verified runs covered metadata, conversation, full capture, credential
redaction, and interrupted or retried work. [Capture results](evidence/langfuse.md) ·
[Session and recovery results](evidence/telemetry-sessions.md)

## Jaeger

1. Start a local Jaeger instance. This all-in-one example exposes the UI and
   HTTP receiver on loopback and stores traces in memory.

   ```sh
   docker run --rm --name tinyharness-jaeger \
     -p 127.0.0.1:16686:16686 \
     -p 127.0.0.1:4318:4318 \
     cr.jaegertracing.io/jaegertracing/jaeger:2.23.0
   ```

   [Jaeger setup](https://www.jaegertracing.io/docs/2.23/getting-started/) ·
   [Deployment and storage](https://www.jaegertracing.io/docs/2.23/deployment/)

2. In another terminal, point one invocation at the local OTLP receiver.

   ```sh
   env -u OTEL_EXPORTER_OTLP_HEADERS -u OTEL_EXPORTER_OTLP_TRACES_HEADERS \
     OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:4318/v1/traces \
     TH_TASK=backend-check tinyharness -p "What is seven plus six? Reply with the number."
   ```

3. In [Jaeger](http://127.0.0.1:16686), select **Service → tinyharness** and
   **Find Traces**. Open a trace to see its agent, model, and HTTP attempt
   spans. In an interactive session, narrow **Span Name** to
   `tinyharness.prompt_suggestion` to see the background suggestion traces.

![Jaeger shows 14 suggestion traces after filtering by tinyharness.prompt_suggestion](evidence/tracing-jaeger.jpg)

The verified local Ollama session produced 14 user turns and 14 suggestions.
All traces used the same conversation ID across resume. [Results, trace links,
and replay command](evidence/jaeger.md)

## MLflow

1. In a separate terminal, start MLflow with a SQL backend store. The example
   keeps the server local and uses a fresh directory for the database and
   artifacts.

   ```sh
   mlflow_demo_dir=$(mktemp -d)
   cd "$mlflow_demo_dir"
   uvx --from mlflow==3.19.0 mlflow server \
     --host 127.0.0.1 --port 5600 --backend-store-uri sqlite:///mlflow.db
   ```

   [MLflow OTLP ingestion](https://mlflow.org/docs/latest/genai/tracing/opentelemetry/ingest/)

2. From your working directory, send one invocation to MLflow. This example
   uses the new server's Default experiment, ID `0`. For an existing server,
   use the ID of the experiment that should receive the traces.

   ```sh
   env -u OTEL_EXPORTER_OTLP_HEADERS \
     OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:5600/v1/traces \
     OTEL_EXPORTER_OTLP_TRACES_HEADERS=x-mlflow-experiment-id=0 \
     TH_TASK=backend-check tinyharness -p "What is seven plus six? Reply with the number."
   ```

3. Open [MLflow](http://127.0.0.1:5600), choose the experiment, and select
   **Traces**. Open the trace to inspect the span tree and attributes.

![MLflow shows a model call with two attempts and an Agent tool with a nested explore subagent](evidence/tracing-mlflow.jpg)

The verified runs covered tool hierarchy, provider retries, accounting, and
content capture. [Results and replay commands](evidence/tracing.md)

## Check another OTLP collector

Use the collector's OTLP/HTTP traces URL. `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`
takes the full URL, including `/v1/traces` where applicable. The general
`OTEL_EXPORTER_OTLP_ENDPOINT` takes a base URL and adds that suffix.

For a saved connection, `tinyharness trace connect URL` sends a test trace before
saving the destination. Or set an endpoint on a single invocation to test it
without replacing a saved connection. Check that the backend shows an agent span
with a nested model call and attempt, then check usage and tool spans in a
multi-step run. [Endpoint configuration and troubleshooting](configuration.md#send-runs-to-a-tracing-tool)
