def serve(config, requests, protocol, *, worker_factory=None):
    """Serve the original JSONL sensor protocol; injectable streams allow offline tests."""
    validate_config(config)
    worker = None
    observation_state = None
    try:
        for line in requests:
            try:
                request = json.loads(line)
                if not isinstance(request, dict) or request.get("op") not in PROTOCOL_OPS:
                    raise ValueError("unsupported operation")
                op = request["op"]
                if worker is None:
                    worker = (worker_factory or V2LiberoWorker)(
                        config, monitor_options=dict(MONITOR_OPTIONS))
                if op == "metadata":
                    result = {**worker.metadata, "agentic_geometry_extension": True,
                              "evaluator_ops": [], "oracle_enabled": False,
                              "worker_protocol_ops": list(PROTOCOL_OPS),
                              "geometry_contract": "astranomy_synchronized_camera_and_fixed_robot"}
                elif op == "tasks":
                    result = {"tasks": worker.tasks()}
                elif op == "reset":
                    # This adapter is scoped to the three approved fresh episodes.
                    if (type(request.get("task_id")) is not int
                            or request["task_id"] != 9
                            or type(request.get("episode_index")) is not int
                            or request["episode_index"] != 0):
                        raise ValueError("approved scope is LIBERO-10 task 9, episode 0")
                    observation_state = None
                    result = worker.reset(request["task_id"], request["episode_index"])
                    observation_state = list(result["observation"]["observation/state"])
                elif op == "step":
                    if observation_state is None:
                        raise ValueError("Reset is required before stepping")
                    result = worker.step(request["action"])
                    observation_state = list(result["observation"]["observation/state"])
                else:
                    if observation_state is None or worker.env is None:
                        raise ValueError("Reset is required before requesting camera calibration")
                    result = extract_geometry_metadata(
                        worker.env, image_size=config.image_size,
                        observation_state=observation_state)
                response = {"ok": True, "result": result}
            except Exception as exc:
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            protocol.write(json.dumps(response, allow_nan=False) + "\n")
            protocol.flush()
    finally:
        if worker is not None:
            worker.close()
    return 0
