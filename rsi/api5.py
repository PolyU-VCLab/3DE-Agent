from __future__ import annotations

import base64
import copy
import json
import logging
import threading
from io import BytesIO
import os
import time
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from urllib3.exceptions import ReadTimeoutError
from PIL import Image
from .image_canvas import prepare_canvas, prepare_mask, restore_canvas, png_bytes, ensure_fresh_image_output
from .errors import ApiTimeoutExhausted, ApiUpstreamExhausted, ToolFailure

class Api5Error(ToolFailure):
    def __init__(self, message: str):
        super().__init__(message, stage="api_response",
                         next_action="inspect_api_error_not_editing_strategy", stop_run=True)


class UpstreamUnavailable(Exception):
    """An explicitly temporary upstream failure."""


def claude_compatible_tools(tools):
    """Describe root alternatives for providers that reject root combinators.

    Only the transmitted schema is adapted. Engine.invoke still validates every
    call against the unchanged complete tool schema before execution.
    """
    result = copy.deepcopy(tools)
    for item in result:
        function = item.get('function', {})
        params = function.get('parameters', {})
        constraints = {}
        for kind in ('oneOf', 'anyOf', 'allOf'):
            if kind not in params:
                continue
            branches = params.pop(kind)
            constraints[kind] = [dict(required=branch.get('required', []),
                selectors={name:{k:spec[k] for k in ('const', 'enum') if k in spec}
                           for name, spec in branch.get('properties', {}).items()
                           if isinstance(spec, dict) and ('const' in spec or 'enum' in spec)})
                for branch in branches]
        if constraints:
            function['description'] = (function.get('description', '') +
                '\nInput alternatives (the original complete schema is enforced on execution): ' +
                json.dumps(constraints, ensure_ascii=False, separators=(',', ':')))
    return result


def is_upstream_failure(error: Any) -> bool:
    return isinstance(error, dict) and (
        error.get('code') in {'upstream_error', 'service_unavailable', 'protocol_error', 'rate_limit_exceeded'}
        or error.get('type') in {'upstream_error', 'server_error', 'service_unavailable', 'rate_limit_exceeded'}
    )


def is_transport_timeout(error: BaseException) -> bool:
    """requests/urllib3 may wrap socket timeouts in ConnectionError/ProtocolError."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, (requests.Timeout, TimeoutError, ReadTimeoutError)):
            return True
        pending.extend(arg for arg in current.args if isinstance(arg, BaseException))
        pending.extend(e for e in (current.__cause__, current.__context__)
                       if isinstance(e, BaseException))
    return False


class Api5Client:
    """Minimal OpenAI-compatible API5 client used by the harness."""

    def __init__(self, base_url: str, api_key: str, model: str = "gpt-5", model_cycle=None, on_model_switch=None):
        if not api_key:
            raise Api5Error("API5 key is empty")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.model_cycle = list(model_cycle or [model])
        if model not in self.model_cycle:
            raise ValueError('Initial model must be in the model cycle')
        self.on_model_switch = on_model_switch
        self.portable_history = False
        self._decision_context = threading.local()
        self.session = requests.Session()
        host = urlparse(self.base_url).hostname
        if host:
            for name in ("NO_PROXY", "no_proxy"):
                values = [item for item in os.environ.get(name, "").split(",") if item]
                if host not in values:
                    values.append(host)
                    os.environ[name] = ",".join(values)

    def _post_json(self, endpoint: str, payload: dict[str, Any], timeout: float = 300) -> dict:
        last_error: Exception | None = None
        attempts = 1 if getattr(self._decision_context, 'single_attempt', False) else 3
        for attempt in range(attempts):
            response = None
            try:
                response = self.session.post(
                    f"{self.base_url}{endpoint}",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    data=json.dumps(payload),
                    timeout=timeout,
                    stream=bool(payload.get("stream")),
                )
                if response.status_code in (429, 500, 502, 503):
                    raise UpstreamUnavailable(f'API returned HTTP {response.status_code}')
                if response.status_code in (408, 504):
                    raise requests.Timeout(f"API returned HTTP {response.status_code}")
                if response.status_code >= 400:
                    raise Api5Error(f"API5 returned {response.status_code}: {response.text[:1200]}")
                if payload.get("stream") and "text/event-stream" in response.headers.get("Content-Type", ""):
                    return self._read_response_stream(response)
                try:
                    result = response.json()
                except ValueError as exc:
                    raise UpstreamUnavailable('Malformed upstream JSON response') from exc
                error = result.get('error') if isinstance(result, dict) else None
                if is_upstream_failure(error):
                    raise UpstreamUnavailable('API upstream unavailable: ' + json.dumps(error, ensure_ascii=False)[:1200])
                return result
            except (UpstreamUnavailable, requests.ConnectionError,
                    requests.exceptions.ChunkedEncodingError,
                    requests.exceptions.ContentDecodingError) as exc:
                last_error = exc
                logging.getLogger(__name__).warning(
                    'API upstream unavailable: endpoint=%s attempt=%d/%d action=%s', endpoint, attempt + 1,
                    attempts, 'exhausted' if attempt == attempts - 1 else 'retry_same_request')
                if attempt == attempts - 1:
                    if attempts == 1:
                        raise Api5Error(f'API upstream failure: {exc}') from exc
                    if is_transport_timeout(exc):
                        raise ApiTimeoutExhausted(endpoint) from exc
                    raise ApiUpstreamExhausted(endpoint) from exc
                time.sleep(2 * (attempt + 1))
            except requests.Timeout as exc:
                last_error = exc
                logging.getLogger(__name__).warning(
                    'API timeout: endpoint=%s attempt=%d/%d action=%s', endpoint, attempt + 1,
                    attempts, 'exhausted' if attempt == attempts - 1 else 'retry_same_request')
                if attempt == attempts - 1:
                    if attempts == 1:
                        raise Api5Error(f'API timeout: {exc}') from exc
                    raise ApiTimeoutExhausted(endpoint) from exc
                time.sleep(2 * (attempt + 1))
            except (requests.RequestException, ValueError, Api5Error) as exc:
                if isinstance(exc, requests.RequestException) and is_transport_timeout(exc):
                    last_error = exc
                    logging.getLogger(__name__).warning(
                        'API timeout: endpoint=%s attempt=%d/%d action=%s', endpoint, attempt + 1,
                        attempts, 'exhausted' if attempt == attempts - 1 else 'retry_same_request')
                    if attempt == attempts - 1:
                        if attempts == 1:
                            raise Api5Error(f'API timeout: {exc}') from exc
                        raise ApiTimeoutExhausted(endpoint) from exc
                    time.sleep(2 * (attempt + 1))
                    continue
                raise Api5Error(str(exc)) from exc
            finally:
                if response is not None:
                    response.close()
        raise Api5Error(str(last_error)) from last_error

    @staticmethod
    def _stream_lines(response):
        try:
            yield from response.iter_lines()
        except requests.ConnectionError as exc:
            # requests wraps urllib3 read timeouts while consuming a streamed body.
            if any(isinstance(arg, ReadTimeoutError) for arg in exc.args):
                raise requests.ReadTimeout(str(exc)) from exc
            raise

    @staticmethod
    def _read_response_stream(response):
        """Accept only the authoritative terminal response, never partial tool arguments."""
        data = []
        for line in Api5Client._stream_lines(response):
            try:
                line = line.decode("utf-8") if isinstance(line, bytes) else line
            except UnicodeError as exc:
                raise UpstreamUnavailable('Invalid upstream stream encoding') from exc
            if line:
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                continue
            if not data:
                continue
            payload = "\n".join(data)
            data.clear()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except (ValueError, UnicodeError) as exc:
                raise UpstreamUnavailable('Malformed upstream response stream') from exc
            kind = event.get("type")
            if kind == "response.completed":
                result = event.get("response")
                if not isinstance(result, dict) or result.get("status") != "completed":
                    raise UpstreamUnavailable("Malformed upstream response.completed event")
                return result
            if kind in {"error", "response.failed", "response.incomplete", "response.cancelled"}:
                error = event.get("error", event)
                if kind == "response.failed" and isinstance(event.get("response"), dict):
                    error = event["response"].get("error", error)
                if isinstance(error, dict) and error.get("code") in {
                    "stream_timeout", "upstream_timeout", "request_timeout", "timeout",
                }:
                    raise requests.ReadTimeout(
                        "Responses stream timeout: " + json.dumps(event, ensure_ascii=False)[:1200]
                    )
                if is_upstream_failure(error):
                    raise UpstreamUnavailable("Responses upstream unavailable: " + json.dumps(error, ensure_ascii=False)[:1200])
                raise Api5Error("Responses stream failed: " + json.dumps(event, ensure_ascii=False)[:1200])
        raise UpstreamUnavailable("Responses stream ended without response.completed; partial output discarded")

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], *,
             tool_choice: Any = "auto", max_tokens: int = 2048,
             reasoning_effort: str = "high", parallel_tool_calls: bool = False) -> dict[str, Any]:
        failures = 0
        while True:
            # Encrypted reasoning belongs to the original model. Across models,
            # preserve visible messages and tool calls/results, not opaque state.
            history = ([{k:v for k,v in message.items()
                         if k in ('role', 'content', 'tool_calls', 'tool_call_id', 'name')
                         and not (k == 'tool_calls' and not v)}
                        for message in messages] if self.portable_history else messages)
            try:
                self._decision_context.single_attempt = True
                try:
                    response = self._chat_once(history, tools, tool_choice=tool_choice,
                        max_tokens=max_tokens, reasoning_effort=reasoning_effort,
                        parallel_tool_calls=parallel_tool_calls)
                    content = response.get('content')
                    if not response.get('tool_calls') and (content is None or
                            (isinstance(content, str) and not content.strip()) or content == []):
                        raise Api5Error('Empty decision response: no text or tool calls')
                    return response
                finally:
                    self._decision_context.single_attempt = False
            except (ApiTimeoutExhausted, ApiUpstreamExhausted, Api5Error) as exc:
                # _post_json already performs three attempts for transport/upstream
                # failures; other unusable API responses represent one attempt.
                failures += 3 if isinstance(exc, (ApiTimeoutExhausted, ApiUpstreamExhausted)) else 1
                logging.getLogger(__name__).warning(
                    'Decision API failed: model=%s attempts=%d/3 error=%s',
                    self.model, min(failures, 3), str(exc)[:240])
                if failures < 3:
                    time.sleep(2 * failures)
                    continue
                previous = self.model
                self.model = self.model_cycle[(self.model_cycle.index(previous) + 1) % len(self.model_cycle)]
                self.portable_history = True
                failures = 0
                reason = ('three_timeouts' if isinstance(exc, ApiTimeoutExhausted) else
                          'three_upstream_failures' if isinstance(exc, ApiUpstreamExhausted) else
                          'three_api_failures')
                logging.getLogger(__name__).warning('Decision model unavailable after 3 attempts: %s -> %s (%s)', previous, self.model, reason)
                if self.on_model_switch:
                    self.on_model_switch(previous, self.model, reason)

    def _chat_once(self, messages, tools, *, tool_choice, max_tokens, reasoning_effort, parallel_tool_calls):
        if any(self.model.startswith(p) for p in ('gpt-5', 'gpt-6', 'o3', 'o4')):
            return self._responses_chat(messages, tools, tool_choice=tool_choice,
                                        max_tokens=max_tokens, reasoning_effort=reasoning_effort,
                                        parallel_tool_calls=parallel_tool_calls)
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": claude_compatible_tools(tools) if self.model.lower().startswith('claude') else tools,
            "tool_choice": tool_choice,
            "parallel_tool_calls": parallel_tool_calls,
            "reasoning_effort": reasoning_effort,
            # Keep the response bounded even when an agent batches independent calls.
            "max_tokens": max_tokens,
        }
        if "kimi" in self.model.lower():
            payload["thinking"] = {"type": "disabled"}
            payload.pop("reasoning_effort", None)
        result = self._post_json("/v1/chat/completions", payload)
        try:
            choice = result["choices"][0]
            if choice.get('finish_reason') in ('length', 'max_tokens'):
                raise Api5Error('Chat response incomplete: output token limit reached; no tools executed')
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise Api5Error(f"Unexpected chat response: {result}") from exc
        if self.model.lower().startswith("qwen"):
            self._normalize_qwen_arguments(message, tools)
        return message

    def _responses_chat(self, messages, tools, *, tool_choice, max_tokens,
                        reasoning_effort, parallel_tool_calls):
        """Keep the harness chat contract while preserving Responses reasoning items."""
        items = []
        normalized_function_ids = 0
        for message in messages:
            if message.get('_responses_output') is not None:
                for item in message['_responses_output']:
                    # Some proxy responses attach image-generation metadata to
                    # ordinary conversation items, then reject it on replay.
                    # Keep raw history intact and never touch tool arguments.
                    replay_fields = {
                        'function_call': {'type', 'id', 'call_id', 'name', 'arguments',
                                          'status', 'namespace', 'caller', 'async', 'async_'},
                        'message': {'type', 'id', 'role', 'content', 'status', 'phase'},
                        'reasoning': {'type', 'id', 'summary', 'content',
                                      'encrypted_content', 'status'},
                    }.get(item.get('type'))
                    extras = set(item) - replay_fields if replay_fields is not None else set()
                    if extras:
                        item = {key: value for key, value in item.items() if key in replay_fields}
                        warnings.warn('Omitted unsupported top-level ' + ','.join(sorted(extras))
                                      + ' from replay item; arguments and reasoning preserved',
                                      RuntimeWarning)
                    # Some gateways emit item_* IDs but later reject them for
                    # function_call replay. The optional item ID is not call_id:
                    # omit only malformed IDs, preserving tool/result linkage,
                    # original audit history, and all encrypted reasoning.
                    if (item.get('type') == 'function_call' and 'id' in item
                            and not str(item['id']).startswith('fc')):
                        item = {key: value for key, value in item.items() if key != 'id'}
                        normalized_function_ids += 1
                    items.append(item)
                continue
            role = message['role']
            content = message.get('content') or ''
            if role == 'tool':
                items.append({'type': 'function_call_output',
                              'call_id': message['tool_call_id'], 'output': content})
                continue
            if isinstance(content, list):
                converted = []
                for part in content:
                    if part['type'] == 'text':
                        converted.append({'type': 'input_text', 'text': part['text']})
                    elif part['type'] == 'image_url':
                        image = part['image_url']
                        converted.append({'type': 'input_image', 'image_url': image['url'],
                                          'detail': image.get('detail', 'auto')})
                    else:
                        raise Api5Error(f"Unsupported Responses content type: {part['type']}")
                content = converted
            if content:
                items.append({'role': role, 'content': content})
            for call in message.get('tool_calls') or []:
                items.append({'type': 'function_call', 'call_id': call['id'],
                              'name': call['function']['name'],
                              'arguments': call['function']['arguments']})
        if normalized_function_ids:
            warnings.warn(
                f'Omitted {normalized_function_ids} malformed function item IDs; '
                'call IDs and reasoning history preserved', RuntimeWarning,
            )
        functions = []
        for tool in tools:
            if tool.get('type') != 'function':
                raise Api5Error('Responses adapter only supports function tools')
            functions.append({'type': 'function', **tool['function'],
                              'strict': tool['function'].get('strict', False)})
        if isinstance(tool_choice, dict) and tool_choice.get('type') == 'function':
            tool_choice = {'type': 'function', 'name': tool_choice['function']['name']}
        payload = {
            'model': self.model, 'input': items, 'tools': functions,
            'tool_choice': tool_choice, 'parallel_tool_calls': parallel_tool_calls,
            'reasoning': {'effort': reasoning_effort},
            'max_output_tokens': max(8192, max_tokens),
            'store': False, 'include': ['reasoning.encrypted_content'],
            'stream': True,
        }
        recovery = None
        try:
            result = self._post_json('/v1/responses', payload)
        except Api5Error as exc:
            signature_error = next((code for code in
                ('invalid_encrypted_content', 'thinking_signature_invalid') if code in str(exc)), None)
            if signature_error is None:
                raise
            # Some third-party routes cannot replay their own encrypted state.
            # Recover from visible history only; retain high reasoning and every
            # function call/result. Never silently treat this as full-state replay.
            public = []
            for item in items:
                kind = item.get('type')
                if kind == 'reasoning':
                    continue
                if kind == 'function_call':
                    public.append({key: item[key] for key in
                                   ('type', 'call_id', 'name', 'arguments')})
                elif kind == 'message' and item.get('role') == 'assistant':
                    public.append({'role': 'assistant', 'content': '\n'.join(
                        p.get('text', p.get('refusal', '')) for p in item.get('content', []))})
                else:
                    public.append(item)
            recovery = signature_error + ': replayed visible history without opaque reasoning'
            warnings.warn(recovery, RuntimeWarning)
            result = self._post_json('/v1/responses', {**payload, 'input': public})
        if result.get('status') != 'completed' or not isinstance(result.get('output'), list):
            raise Api5Error(f"Responses not completed: {result.get('status')}; "
                            f"details={result.get('incomplete_details')}; error={result.get('error')}")
        output = result['output']
        texts, calls = [], []
        for index, item in enumerate(output):
            if not isinstance(item, dict) or not isinstance(item.get('type'), str):
                raise Api5Error(f"Malformed Responses output item at index {index}; no tools executed")
            if item['type'] == 'message':
                texts.extend(p.get('text', p.get('refusal', '')) for p in item.get('content', []))
            elif item['type'] == 'function_call':
                invalid = [key for key in ('call_id', 'name', 'arguments')
                           if not isinstance(item.get(key), str) or not item[key].strip()]
                if invalid:
                    shapes = {
                        key: {"present": key in item,
                              "type": type(item.get(key)).__name__,
                              "string_length": (len(item[key])
                                                if isinstance(item.get(key), str) else None)}
                        for key in invalid
                    }
                    raise Api5Error(
                        f"Malformed Responses function_call at index {index}: "
                        f"missing/invalid fields={invalid}; no tools executed. "
                        f"Field shapes={shapes}. "
                        "Do not substitute empty arguments or change the editing strategy."
                    )
                calls.append({'id': item['call_id'], 'type': 'function',
                              'function': {'name': item['name'], 'arguments': item['arguments']}})
            elif item['type'] != 'reasoning':
                raise Api5Error(f"Unsupported Responses output type: {item['type']}")
        return {'role': 'assistant', 'content': '\n'.join(texts), 'tool_calls': calls,
                '_responses_output': output, '_responses_recovery': recovery,
                '_responses_normalized_function_ids': normalized_function_ids}

    @staticmethod
    def _normalize_qwen_arguments(message: dict, tools: list[dict]) -> None:
        """Decode gateway nullable/structured values; never invent missing IDs."""
        schemas = {t['function']['name']: t['function'].get('parameters', {}).get('properties', {})
                   for t in tools if t.get('type') == 'function'}
        audit = []
        for call in message.get('tool_calls') or []:
            function = call.get('function', {})
            properties = schemas.get(function.get('name'), {})
            raw = function.get('arguments')
            try:
                arguments = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(arguments, dict):
                continue
            changed = []
            for key, value in arguments.items():
                declared = properties.get(key, {}).get('type', [])
                types = [declared] if isinstance(declared, str) else declared
                if not isinstance(value, str) or 'string' in types:
                    continue
                if 'null' in types and value.strip().lower() in ('', 'null', 'none'):
                    arguments[key] = None
                    changed.append(key)
                elif 'array' in types or 'object' in types:
                    try:
                        decoded = json.loads(value)
                    except ValueError:
                        continue
                    if ((isinstance(decoded, list) and 'array' in types)
                            or (isinstance(decoded, dict) and 'object' in types)):
                        arguments[key] = decoded
                        changed.append(key)
            if changed:
                function['arguments'] = json.dumps(arguments, ensure_ascii=False)
                audit.append({'tool': function.get('name'), 'raw_arguments': raw,
                              'normalized_fields': changed})
        if audit:
            message['_harness_argument_normalization'] = audit

    def generate_image(self, prompt: str, output: Path, *, model: str) -> Path:
        ensure_fresh_image_output(output)
        result = self._post_json('/v1/images/generations', {
            'model': model, 'prompt': prompt, 'size': '1024x1024',
            'quality': 'high', 'output_format': 'png',
        }, timeout=600)
        raw_bytes = self._image_response_bytes(result)
        output.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(BytesIO(raw_bytes)) as image:
            image.save(output, format='PNG')
        return output

    def edit_image(self, source: Path, prompt: str, output: Path, *, model: str) -> Path:
        return self.edit_images([source], prompt, output, model=model)

    def edit_images(
        self,
        sources: list[Path],
        prompt: str,
        output: Path,
        *,
        model: str,
        size: str = "1024x1024",
        quality: str = "high",
        input_fidelity: str | None = None,
        mask: Path | None = None,
        target_index: int = 0,
    ) -> Path:
        ensure_fresh_image_output(output)
        if not sources:
            raise ValueError("edit_images requires at least one source image")
        if mask is not None and len(sources) != 1:
            raise ValueError("a masked image edit requires exactly one source image")
        if not 0 <= target_index < len(sources):
            raise ValueError("target_index must identify the image being edited")
        try:
            canvas_size = tuple(int(part) for part in size.split("x"))
            if len(canvas_size) != 2 or min(canvas_size) <= 0:
                raise ValueError()
        except (ValueError, AttributeError) as exc:
            raise ValueError("Image API size must be explicit WIDTHxHEIGHT") from exc
        prepared = [prepare_canvas(source, canvas_size) for source in sources]
        mapping = prepared[target_index][1]
        audit_dir = output.with_suffix(".api")
        audit_dir.mkdir(parents=True, exist_ok=False)
        field_name = "image" if len(sources) == 1 else "image[]"
        files = []
        for index, (canvas, _) in enumerate(prepared):
            payload = png_bytes(canvas)
            filename = f"input_{index}.png"
            (audit_dir / filename).write_bytes(payload)
            files.append((field_name, (filename, payload, "image/png")))
        if mask is not None:
            payload = png_bytes(prepare_mask(mask, mapping))
            (audit_dir / "mask.png").write_bytes(payload)
            files.append(("mask", ("mask.png", payload, "image/png")))
        prompt += (
            f"\nCanvas contract: edit Image {target_index + 1} and return its entire "
            f"{size} canvas. Images are aspect-preserving letterboxed inputs. "
            "Keep the target's framing, content placement and padding unchanged; "
            "do not crop, zoom, stretch, or remove the padding."
        )
        audit = {"policy": "full_frame_letterbox_v1", "target_index": target_index,
                 "inputs": [{"source": str(source), **item[1].to_dict()}
                            for source, item in zip(sources, prepared)], "prompt": prompt}
        (audit_dir / "mapping.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        form_data = {
            "model": model,
            "prompt": prompt,
            "size": size,
            "quality": quality,
            "output_format": "png",
        }
        if input_fidelity is not None:
            form_data["input_fidelity"] = input_fidelity
        last_error: Exception | None = None
        result: dict[str, Any] | None = None
        for attempt in range(3):
            try:
                response = self.session.post(
                    f"{self.base_url}/v1/images/edits",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=form_data,
                    files=files,
                    timeout=600,
                )
                if response.status_code in (408, 504):
                    raise requests.Timeout(f"API returned HTTP {response.status_code}")
                if response.status_code >= 400:
                    raise Api5Error(
                        f"API5 returned {response.status_code}: {response.text[:1200]}"
                    )
                result = response.json()
                break
            except requests.Timeout as exc:
                last_error = exc
                if attempt == 2:
                    raise ApiTimeoutExhausted("/v1/images/edits") from exc
                time.sleep(2 * (attempt + 1))
            except (requests.RequestException, ValueError, Api5Error) as exc:
                if isinstance(exc, requests.RequestException) and is_transport_timeout(exc):
                    last_error = exc
                    if attempt == 2:
                        raise ApiTimeoutExhausted("/v1/images/edits") from exc
                    time.sleep(2 * (attempt + 1))
                    continue
                raise Api5Error(str(exc)) from exc
        if result is None:
            raise Api5Error(str(last_error)) from last_error
        raw_bytes = self._image_response_bytes(result)
        raw_path = audit_dir / "response.png"
        raw_path.write_bytes(raw_bytes)
        try:
            with Image.open(BytesIO(raw_bytes)) as image:
                restored = restore_canvas(image, mapping)
            restored.save(output, format="PNG")
        except (OSError, ValueError) as exc:
            raise Api5Error(f"Cannot restore image API canvas: {exc}; raw response: {raw_path}") from exc
        return output

    def _image_response_bytes(self, result: dict) -> bytes:
        try:
            item = result["data"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise Api5Error(f"Unexpected image edit response: {result}") from exc
        if not isinstance(item, dict):
            raise Api5Error(f"Unexpected image edit item: {item!r}")
        if item.get("b64_json"):
            raw_bytes = base64.b64decode(str(item["b64_json"]))
        elif item.get("url"):
            for attempt in range(3):
                try:
                    response = self.session.get(str(item["url"]), timeout=180)
                    if response.status_code in (408, 504):
                        raise requests.Timeout(f"Image download returned HTTP {response.status_code}")
                    response.raise_for_status()
                    break
                except requests.Timeout as exc:
                    if attempt == 2:
                        raise ApiTimeoutExhausted("image_download") from exc
                    time.sleep(2 * (attempt + 1))
                except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError) as exc:
                    if attempt == 2:
                        raise ToolFailure(
                            "IMAGE_DOWNLOAD_FAILED: generated image could not be downloaded after "
                            "3 attempts at the same URL. Do not regenerate or change editing strategy.",
                            stage="image_download", next_action="report_and_stop", stop_run=True,
                            attempts=3, error_type=type(exc).__name__,
                        ) from exc
                    time.sleep(2 * (attempt + 1))
                except requests.RequestException as exc:
                    raise ToolFailure(
                        "IMAGE_DOWNLOAD_FAILED: image download request rejected; do not regenerate.",
                        stage="image_download", next_action="report_and_stop", stop_run=True,
                        error_type=type(exc).__name__,
                    ) from exc
            raw_bytes = response.content
        else:
            raise Api5Error(f"Image edit response contains neither b64_json nor url: {item}")
        return raw_bytes
