import asyncio
import logging
import os
import re
import time
from pathlib import Path
from typing import Optional, Dict, Any
import aiohttp

from shared.connector_config import ConnectorConfig
from shared.connector_rabbitmq import ConnectorRabbitMQ
from shared.models import CompletionResult
from shared.message_contract import (
    StatusEnvelope,
    StatusType,
    TaskState,
    map_status_to_task_state,
    KeyNames,
    to_dict,
)
from shared.worker_presence import WorkerPresence
from shared.worker_state import WorkerState
from agent.app.agent import Agent
from agent.app.connector_llm import ConnectorLLM
from agent.app.connector_search import create_search_backend
from agent.app.connector_http import ConnectorHttp
from agent.app.connector_browser import ConnectorBrowser
from agent.app.connector_reader import create_page_fallback
from agent.app.connector_chroma import ConnectorChroma
from agent.app.agent_io import AgentIO
from agent.app.telemetry import TelemetrySession
from agent.app.idea_evidence import build_evidence, summarize_run_usage
from agent.app.startup_preflight import run_startup_preflight
from shared.storage import RedisTaskStorage


class InterfaceAgent:
    """
    Consumes tasks from RabbitMQ and runs the Agent.
    Publishes status transitions: accepted -> started -> in_progress -> completed | error
    Creates a new agent for every task, handles 1 task at a time.
    Connectors are initialized once and reused across all mandates.
    """

    def __init__(self, connector_config: ConnectorConfig):
        self.config = connector_config
        self.logger = logging.getLogger(self.__class__.__name__)
        
        self.rabbitmq = ConnectorRabbitMQ(self.config)
        self.storage = RedisTaskStorage(self.config)
        self._presence = WorkerPresence(self.config, worker_type="agent")
        self._state = WorkerState(self.config, worker_type="agent", worker_id=self._presence.worker_id)
        
        self.connector_llm = ConnectorLLM(self.config)
        self.connector_search = create_search_backend(self.config)
        self.connector_http = ConnectorHttp(self.config)
        self.connector_chroma = ConnectorChroma(self.config)
        self.connector_browser = create_page_fallback(self.config)
        
        self._consumer_task: Optional[asyncio.Task] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        self._presence_task: Optional[asyncio.Task] = None
        self._waiting_task: Optional[asyncio.Task] = None
        self.agent: Optional[Agent] = None
        self.correlation_id: Optional[str] = None
        self.mandate: Optional[str] = None
        self.worker_ready: bool = False
        self._telemetry: Optional[TelemetrySession] = None

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.stop()

    def _check_dependencies_ready(self) -> bool:
        """Verifies all required dependencies are initialized and ready."""
        return (
            self.connector_llm.llm_api_ready and
            self.connector_search.search_api_ready and
            self.connector_chroma.chroma_api_ready and
            self.rabbitmq.rabbitmq_ready and
            self.storage.connector.redis_ready
        )

    async def _initialize_dependencies(self) -> bool:
        """Initializes all agent connectors and verifies they are ready."""
        self.logger.info("Initializing agent connectors...")
        
        await self.connector_search.__aenter__()
        await self.connector_http.__aenter__()
        
        await self.connector_search.init_search_api()
        await self.connector_chroma.init_chroma()
        await self.storage.connector.init_redis()
    
        if self._check_dependencies_ready():
            self.logger.info("All dependencies ready")
            return True
        else:
            self.logger.warning("Some dependencies not ready")
            return False

    @staticmethod
    async def _cancel_task(task: Optional[asyncio.Task]) -> None:
        """
        Cancel an async task and wait for cancellation.
        """
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def start(self) -> None:
        """Connects to RabbitMQ, initializes dependencies, and starts consuming tasks."""
        if self.worker_ready:
            return
        
        self.logger.info("InterfaceAgent starting")
        
        await self.rabbitmq.connect()
        
        if not await self._initialize_dependencies():
            raise RuntimeError("Failed to initialize dependencies")

        try:
            preflight_enabled = os.environ.get("AGENT_START_PREFLIGHT_ENABLED", "1").lower() in ("1", "true", "yes", "on")
            if preflight_enabled:
                url = os.environ.get(
                    "AGENT_START_PREFLIGHT_URL",
                    "https://en.wikipedia.org/wiki/Python_(programming_language)",
                )
                timeout_seconds = float(os.environ.get("AGENT_START_PREFLIGHT_TIMEOUT_SECONDS", "5"))
                enable_browser = os.environ.get("AGENT_START_PREFLIGHT_BROWSER", "0").lower() in ("1", "true", "yes", "on")
                min_chars = int(os.environ.get("AGENT_START_PREFLIGHT_MIN_CHARS", "2000"))
                fail_hard = os.environ.get("AGENT_START_PREFLIGHT_FAIL_HARD", "0").lower() in ("1", "true", "yes", "on")
                self.logger.info(
                    "[STARTUP_PREFLIGHT] config",
                    extra={
                        "url": url,
                        "timeout_seconds": timeout_seconds,
                        "min_chars": min_chars,
                        "enable_browser": enable_browser,
                        "fail_hard": fail_hard,
                    },
                )
                await run_startup_preflight(
                    url=url,
                    connector_http=self.connector_http,
                    connector_browser=self.connector_browser,
                    timeout_seconds=timeout_seconds,
                    retries=1,
                    enable_browser=enable_browser,
                    min_content_chars=min_chars,
                    fail_hard=fail_hard,
                )
        except Exception as exc:
            self.logger.warning(f"[STARTUP_PREFLIGHT] failed: {exc}")
        
        self._presence_task = asyncio.create_task(self._presence.run())
        self._consumer_task = asyncio.create_task(
            self.rabbitmq.consume_queue(self.config.input_queue, self._handle_task)
        )
        await self._set_worker_state("free")
        self.worker_ready = True
        self.logger.info(f"InterfaceAgent started; consuming '{self.config.input_queue}'")

    async def stop(self) -> None:
        """Stops consuming tasks and closes all connections."""
        if not self.worker_ready:
            return
        
        await self._cancel_task(self._consumer_task)
        self._consumer_task = None
        
        await self._cancel_task(self._heartbeat_task)
        self._heartbeat_task = None
        
        if self._presence_task:
            self._presence.stop()
        
        await self._cancel_task(self._presence_task)
        self._presence_task = None
        
        await self._cancel_task(self._waiting_task)
        self._waiting_task = None

        try:
            await self._state.delete_state()
        except Exception:
            pass

        try:
            await self.rabbitmq.disconnect()
        except Exception as e:
            self.logger.warning(f"Error disconnecting RabbitMQ: {e}")

        try:
            await self.connector_search.__aexit__(None, None, None)
        except Exception as e:
            self.logger.debug(f"Error closing connector_search: {e}")
        try:
            await self.connector_http.__aexit__(None, None, None)
        except Exception as e:
            self.logger.debug(f"Error closing connector_http: {e}")
        try:
            await self.connector_llm.__aexit__(None, None, None)
        except Exception as e:
            self.logger.debug(f"Error closing connector_llm: {e}")
        try:
            await self.connector_browser.close()
        except Exception as e:
            self.logger.debug(f"Error closing connector_browser: {e}")

        self.worker_ready = False
        self.logger.info("InterfaceAgent stopped")

    def _working_ttl_seconds(self) -> int:
        """
        Compute TTL for working/free state updates.

        """
        return int(max(self.config.status_time * 3, 60))

    def _waiting_seconds(self) -> int:
        """
        Duration to remain in waiting state before switching to free.

        """
        return int(os.environ.get("AGENT_IDLE_WAIT_SECONDS", "360"))

    async def _set_worker_state(self, state: str, ttl_seconds: Optional[int] = None) -> None:
        """
        Update worker state in Redis with TTL.

        """
        ttl = ttl_seconds if ttl_seconds is not None else self._working_ttl_seconds()
        try:
            await self._state.set_state(state, ttl_seconds=ttl)
        except Exception:
            pass

    async def _enter_waiting_state(self) -> None:
        """
        Transition to waiting state, then free after the wait window.

        """
        wait_seconds = self._waiting_seconds()
        await self._set_worker_state("waiting", ttl_seconds=wait_seconds + 60)

        async def _wait_and_free() -> None:
            try:
                await asyncio.sleep(wait_seconds)
                await self._set_worker_state("free")
            except asyncio.CancelledError:
                return

        await self._cancel_task(self._waiting_task)
        self._waiting_task = asyncio.create_task(_wait_and_free())

    async def _cancel_waiting_state(self) -> None:
        """
        Cancel waiting timer when new work starts.

        """
        await self._cancel_task(self._waiting_task)
        self._waiting_task = None

    async def _test_connectivity(self) -> Dict[str, bool]:
        """
        Test connectivity to all required services.
        
        """
        connectivity = {
            "rabbitmq": False,
            "redis": False,
            "chroma": False,
            "external_web": False
        }
        
        try:
            if self.rabbitmq.is_ready():
                connectivity["rabbitmq"] = True
                self.logger.info("  OK: RabbitMQ connected")
            else:
                self.logger.warning("  FAIL: RabbitMQ not connected")
        except Exception as e:
            self.logger.warning(f"  FAIL: RabbitMQ check failed: {e}")
        
        try:
            if self.storage.connector.redis_ready:
                client = await self.storage.connector.get_client()
                if client:
                    await client.ping()
                    connectivity["redis"] = True
                    self.logger.info("  OK: Redis connected")
                else:
                    self.logger.warning("  FAIL: Redis client not available")
            else:
                self.logger.warning("  FAIL: Redis not connected")
        except Exception as e:
            self.logger.warning(f"  FAIL: Redis check failed: {e}")
        
        try:
            if self.connector_chroma.chroma_api_ready:
                connectivity["chroma"] = True
                self.logger.info("  OK: Chroma connected")
            else:
                self.logger.warning("  FAIL: Chroma not connected")
        except Exception as e:
            self.logger.warning(f"  FAIL: Chroma check failed: {e}")
        
        try:
            urls_raw = os.environ.get(
                "AGENT_CONNECTIVITY_TEST_URLS",
                "https://example.com,https://www.wikipedia.org,https://www.cloudflare.com",
            )
            urls = [u.strip() for u in urls_raw.split(",") if u.strip()]
            timeout = aiohttp.ClientTimeout(total=6)
            ok_count = 0
            for test_url in urls[:5]:
                result = await self.connector_http.request("GET", test_url, timeout=timeout, retries=1)
                if result and not result.error and result.status in (200, 204, 301, 302):
                    ok_count += 1
            connectivity["external_web"] = ok_count >= 1
            if connectivity["external_web"]:
                self.logger.info(f"  OK: External web access working (ok={ok_count}/{min(len(urls), 5)})")
            else:
                self.logger.warning(f"  FAIL: External web access failed (ok={ok_count}/{min(len(urls), 5)})")
        except Exception as e:
            self.logger.warning(f"  FAIL: External web check failed: {e}")
        
        return connectivity

    async def _handle_task(self, payload: Dict[str, Any]) -> None:
        """Processes a single task from the queue."""

        self.logger.debug("Received task payload", extra={"payload": payload})
        self.correlation_id = payload.get(KeyNames.CORRELATION_ID)
        self.mandate = payload.get(KeyNames.MANDATE)
        max_ticks = int(payload.get(KeyNames.MAX_TICKS, 50))

        if not self.correlation_id or not self.mandate:
            self.logger.warning("Invalid task payload, missing mandate or correlation_id")
            return

        self._telemetry = self._build_telemetry()

        skip_phrase = os.environ.get("AGENT_SKIP_PHRASE", "skipskipskip")
        visit_phrase = os.environ.get("AGENT_VISIT_PHRASE", "visitvisitvisit")

        await self._cancel_waiting_state()
        await self._set_worker_state("working")

        if visit_phrase and visit_phrase.lower() in self.mandate.lower():
            self.logger.info(
                f"VISIT MODE: Mandate contains visit phrase '{visit_phrase}' - performing direct URL visit",
                extra={
                    "correlation_id": self.correlation_id,
                    "mandate": (self.mandate[:200] + "…") if isinstance(self.mandate, str) and len(self.mandate) > 200 else self.mandate,
                },
            )
            await self._publish_status(StatusType.ACCEPTED, max_ticks=max_ticks)
            await self._publish_status(StatusType.STARTED, max_ticks=max_ticks)

            url_match = re.search(r"https?://\S+", self.mandate or "")
            default_url = os.environ.get(
                "AGENT_VISIT_DEFAULT_URL",
                "https://en.wikipedia.org/wiki/Main_Page",
            )
            if url_match:
                url = url_match.group(0)
            else:
                url = default_url
                self.logger.info(
                    "VISIT MODE: No URL found in mandate; using default URL",
                    extra={"correlation_id": self.correlation_id, "default_url": default_url},
                )
            visit_timeout = float(os.environ.get("AGENT_VISIT_MODE_TIMEOUT_SECONDS", "20"))
            self.logger.info(
                "VISIT MODE: Visiting URL",
                extra={"correlation_id": self.correlation_id, "url": url, "timeout_seconds": visit_timeout},
            )

            agent_io = AgentIO(
                connector_llm=self.connector_llm,
                connector_search=self.connector_search,
                connector_http=self.connector_http,
                connector_chroma=self.connector_chroma,
                connector_browser=self.connector_browser,
                telemetry=self._telemetry,
                collection_name=f"agent_visit_{self.correlation_id or 'unknown'}",
            )
            try:
                page_text = await agent_io.visit(url, timeout_seconds=visit_timeout)
                completion = CompletionResult(
                    correlation_id=self.correlation_id,
                    success=True,
                    deliverables=[page_text],
                    notes=f"VISIT MODE: Direct visit of {url} completed",
                )
                await self._publish_status(
                    StatusType.COMPLETED,
                    max_ticks=max_ticks,
                    result=completion.result(),
                )
                self._finalize_telemetry(success=True)
            except Exception as exc:
                self.logger.exception(
                    "VISIT MODE: Direct visit failed",
                    extra={"correlation_id": self.correlation_id, "url": url},
                )
                completion = CompletionResult(
                    correlation_id=self.correlation_id,
                    success=False,
                    deliverables=[],
                    notes=f"VISIT MODE: Direct visit failed for {url}: {exc}",
                )
                await self._publish_status(
                    StatusType.COMPLETED,
                    max_ticks=max_ticks,
                    result=completion.result(),
                )
                self._finalize_telemetry(success=False)

            self._clear_task_telemetry()
            await self._enter_waiting_state()
            return

        if skip_phrase and skip_phrase.lower() in self.mandate.lower():
            self.logger.info(
                f"SKIP MODE: Mandate contains skip phrase '{skip_phrase}' - testing connectivity only",
                extra={
                    "correlation_id": self.correlation_id,
                    "mandate": (self.mandate[:200] + "…") if isinstance(self.mandate, str) and len(self.mandate) > 200 else self.mandate,
                },
            )
            await self._publish_status(StatusType.ACCEPTED, max_ticks=max_ticks)
            await self._publish_status(StatusType.STARTED, max_ticks=max_ticks)
            
            self.logger.info("=== Testing Connectivity ===")
            connectivity = await self._test_connectivity()
            
            all_connected = all(connectivity.values())
            status_msg = "All services connected" if all_connected else "Some services not connected"
            
            skip_delay_seconds = int(os.environ.get("AGENT_SKIP_DELAY_SECONDS", "10"))
            self.logger.info(f"SKIP MODE: Waiting {skip_delay_seconds}s to allow queue to fill up for testing...")
            await asyncio.sleep(skip_delay_seconds)
            
            result_msg = f"SKIP MODE: {status_msg}\n"
            result_msg += f"RabbitMQ: {'[OK]' if connectivity['rabbitmq'] else '[FAIL]'}\n"
            result_msg += f"Redis: {'[OK]' if connectivity['redis'] else '[FAIL]'}\n"
            result_msg += f"Chroma: {'[OK]' if connectivity['chroma'] else '[FAIL]'}\n"
            result_msg += f"External API: {'[OK]' if connectivity['external_api'] else '[FAIL]'}\n"
            
            completion = CompletionResult(
                correlation_id=self.correlation_id,
                success=all_connected,
                deliverables=[result_msg],
                notes=f"Connectivity test results: {connectivity}"
            )
            
            self.logger.info(f"SKIP MODE: Connectivity test complete - {status_msg}")
            await self._publish_status(
                StatusType.COMPLETED,
                max_ticks=max_ticks,
                result=completion.result(),
            )
            self._finalize_telemetry(success=all_connected)
            self._clear_task_telemetry()
            await self._enter_waiting_state()
            return

        self.logger.info(
            "Starting task",
            extra={
                "correlation_id": self.correlation_id,
                "mandate": (self.mandate[:200] + "…") if isinstance(self.mandate, str) and len(self.mandate) > 200 else self.mandate,
                "max_ticks": max_ticks,
            },
        )
        await self._publish_status(StatusType.ACCEPTED, max_ticks=max_ticks)
        await self._publish_status(StatusType.STARTED, max_ticks=max_ticks)

        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        try:
            agent_io = AgentIO(
                connector_llm=self.connector_llm,
                connector_search=self.connector_search,
                connector_http=self.connector_http,
                connector_chroma=self.connector_chroma,
                connector_browser=self.connector_browser,
                telemetry=self._telemetry,
                collection_name=f"agent_memory_{self.correlation_id or 'unknown'}",
            )
            self.agent = Agent(
                mandate=self.mandate,
                max_ticks=max_ticks,
                connector_llm=self.connector_llm,
                connector_search=self.connector_search,
                connector_http=self.connector_http,
                connector_chroma=self.connector_chroma,
                connector_browser=self.connector_browser,
                agent_io=agent_io,
            )
            async with self.agent:
                result = await self.agent.run()

            success = bool(result.get("success", True)) if isinstance(result, dict) else True
            deliverables = []
            if isinstance(result, dict) and "deliverables" in result:
                deliverables = result.get("deliverables") or []
            elif self.agent and getattr(self.agent, "deliverables", None):
                deliverables = list(self.agent.deliverables)
            elif isinstance(result, dict) and result.get("final_deliverable"):
                deliverables = [result.get("final_deliverable")]

            notes = ""
            if isinstance(result, dict):
                notes = result.get("notes") or result.get("action_summary") or ""

            try:
                default_model = self.connector_llm.get_model() if self.connector_llm else ""
            except Exception:
                default_model = ""
            evidence = build_evidence(result, self._telemetry, default_model=default_model)

            completion = CompletionResult(
                correlation_id=self.correlation_id,
                success=success,
                deliverables=deliverables,
                notes=notes,
                evidence=evidence,
            )

            self.logger.info(
                "Task completed",
                extra={
                    "correlation_id": self.correlation_id,
                    "success": success,
                    "deliverables_count": len(deliverables),
                },
            )
            await self._publish_status(
                StatusType.COMPLETED,
                max_ticks=max_ticks,
                result=completion.result(),
            )
            self._finalize_telemetry(success=success)
        except Exception as e:
            self.logger.exception("Agent execution failed")
            deliverables = []
            if self.agent and getattr(self.agent, "deliverables", None):
                try:
                    deliverables = list(self.agent.deliverables)
                except Exception:
                    deliverables = []
            notes = f"Internal agent error: {str(e)}"

            # Structured failure detail + usage so a caller learns WHAT went wrong, not just
            # a bare success:false. (The non-DAG legacy path also lands here.)
            try:
                default_model = self.connector_llm.get_model() if self.connector_llm else ""
            except Exception:
                default_model = ""
            failure_evidence = {"failure": {"stage": "execution", "reason": str(e), "retryable": False}}
            usage = summarize_run_usage(self._telemetry, default_model)
            if usage.get("llm_calls"):
                failure_evidence["usage"] = usage

            if deliverables:
                completion = CompletionResult(
                    correlation_id=self.correlation_id,
                    success=False,
                    deliverables=deliverables,
                    notes=notes,
                    evidence=failure_evidence,
                )
                await self._publish_status(
                    StatusType.COMPLETED,
                    max_ticks=max_ticks,
                    result=completion.result(),
                )
            else:
                # No deliverables: status stays ERROR, but carry the structured failure detail +
                # usage in `result` — the SAME channel the COMPLETED branch uses — so a caller
                # learns WHAT went wrong, not just a bare error string. `result` flows through
                # redis -> supabase -> GET /tasks/{id} automatically (TaskResult.evidence already
                # exists), whereas a bespoke top-level envelope field would be dropped at the
                # gateway sync / read boundaries.
                completion = CompletionResult(
                    correlation_id=self.correlation_id,
                    success=False,
                    deliverables=[],
                    notes=notes,
                    evidence=failure_evidence,
                )
                await self._publish_status(
                    StatusType.ERROR,
                    max_ticks=max_ticks,
                    error=str(e),
                    result=completion.result(),
                )
            self._finalize_telemetry(success=False)
        finally:
            await self._cancel_task(self._heartbeat_task)
            self.agent = None
            self._clear_task_telemetry()
            self.correlation_id = None
            self.mandate = None
            await self._enter_waiting_state()

    def _build_telemetry(self) -> Optional[TelemetrySession]:
        """
        Build a telemetry session when tracking is enabled.
        """
        if not self.config.enable_tracking:
            return None
        trace_dir = (self.config.trace_dir or "").strip()
        trace_path = None
        if trace_dir:
            ts = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{ts}_agent_trace_{self.correlation_id or 'unknown'}.jsonl"
            trace_path = Path(trace_dir) / filename
        return TelemetrySession(
            enabled=True,
            mandate=self.mandate,
            correlation_id=self.correlation_id,
            trace_path=trace_path,
        )

    def _finalize_telemetry(self, success: Optional[bool] = None) -> None:
        """
        Finalize telemetry if enabled.
        """
        if self._telemetry:
            self._telemetry.finish(success=success)

    def _clear_task_telemetry(self) -> None:
        """
        Clear telemetry from connectors after a task finishes.
        """
        if self.connector_llm:
            self.connector_llm.clear_telemetry()
        if self.connector_search:
            self.connector_search.clear_telemetry()
        if self.connector_http:
            self.connector_http.clear_telemetry()
        if self.connector_chroma:
            self.connector_chroma.clear_telemetry()
        if self.connector_browser:
            self.connector_browser.clear_telemetry()
        self._telemetry = None

    async def _publish_status(self, status_type: StatusType, **kwargs) -> None:
        """Publishes a status update for the current task."""
        envelope = StatusEnvelope(
            type=status_type,
            mandate=self.mandate,
            correlation_id=self.correlation_id,
            **kwargs
        )
        try:
            payload = to_dict(envelope)
        except Exception:
            try:
                payload = envelope.model_dump(exclude_none=True)
            except Exception:
                payload = envelope.dict(exclude_none=True)
        self.logger.debug(
            "Publishing status",
            extra={
                "type": str(status_type),
                "correlation_id": self.correlation_id,
                "fields": {k: v for k, v in kwargs.items() if k in {"tick", "max_ticks", "error"}},
            },
        )
        await self.rabbitmq.publish_status(payload)

        try:
            state: TaskState = map_status_to_task_state(status_type)

            updates = {
                "status": state.value,
            }
            if self.mandate is not None:
                updates["mandate"] = self.mandate
            if "tick" in kwargs and kwargs.get("tick") is not None:
                updates["tick"] = kwargs.get("tick")
            if "max_ticks" in kwargs and kwargs.get("max_ticks") is not None:
                try:
                    updates["max_ticks"] = int(kwargs.get("max_ticks"))
                except Exception:
                    pass
            if "result" in kwargs and kwargs.get("result") is not None:
                updates["result"] = kwargs.get("result")
            if "error" in kwargs and kwargs.get("error") is not None:
                updates["error"] = kwargs.get("error")

            if self.correlation_id:
                await self.storage.update_task(self.correlation_id, updates)
        except Exception:
            pass

    async def _heartbeat_loop(self) -> None:
        """Publishes periodic in-progress status updates while a task is running."""
        interval = self.config.status_time
        try:
            while True:
                if self.agent is None:
                    return
                self.logger.debug(
                    "Heartbeat tick",
                    extra={
                        "correlation_id": self.correlation_id,
                        "current_tick": getattr(self.agent, "current_tick", None),
                        "max_ticks": getattr(self.agent, "max_ticks", None),
                    },
                )
                await self._publish_status(
                    StatusType.IN_PROGRESS,
                    tick=self.agent.current_tick,
                    max_ticks=self.agent.max_ticks,
                    history_length=len(self.agent.history),
                    notes_len=len(self.agent.notes),
                    deliverables_count=len(self.agent.deliverables),
                )
                await self._set_worker_state("working")
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            return
