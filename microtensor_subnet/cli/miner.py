from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import signal
from pathlib import Path
from types import FrameType
from typing import Any

from microtensor_subnet.chain.client import ChainError
from microtensor_subnet.chain.wallet import hotkey_address, sign_bytes
from microtensor_subnet.cli.common import (
    add_chain_arguments,
    add_common_arguments,
    chain_config,
    fail,
    open_client,
    open_wallet,
)
from microtensor_subnet.core.constants import PUBLIC_SERVER_URL
from microtensor_subnet.validator import items, runner, spotcheck
from microtensor_subnet.validator.client import ServerClient, ServerError
from microtensor_subnet.validator.sandbox import SandboxError
from microtensor_subnet.validator.sandbox.docker import DockerError

log = logging.getLogger("microtensor_subnet.cli.miner")


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("miner", help="run and replay your own evaluation")
    inner = parser.add_subparsers(dest="action", required=True)

    run = inner.add_parser("run", help="evaluate your submission on this GPU and upload")
    _add_run_arguments(run)
    run.add_argument("--dry-run", action="store_true", help="write the transcript, skip upload")
    run.add_argument("--item-limit", type=int, default=0, help="development only")
    run.add_argument(
        "--commitment",
        default="",
        help="the on-chain commitment string; read from the chain when omitted",
    )
    run.add_argument(
        "--engine-url",
        default=os.environ.get("MT_ENGINE_URL", ""),
        help="send model calls to this remote engine and start no engine container",
    )
    run.add_argument(
        "--engine-key",
        default=os.environ.get("MT_ENGINE_KEY", ""),
        help="the bearer token of the remote engine",
    )
    run.add_argument(
        "--for-miner",
        default=os.environ.get("MT_FOR_MINER", ""),
        help="run and upload for this hotkey, signing with a stand in key the arena names",
    )
    run.add_argument(
        "--hotkey",
        default=os.environ.get("MT_MINER_HOTKEY", ""),
        help="run for this hotkey address with no wallet; mt miner upload signs and sends it",
    )
    run.set_defaults(handler=_run)

    token = inner.add_parser(
        "token", help="save your relay token for a run on a machine without your hotkey"
    )
    token.add_argument("--arena", required=True)
    token.add_argument("--server", default=os.environ.get("MT_SERVER_URL", PUBLIC_SERVER_URL))
    token.add_argument(
        "--stand-in",
        action="store_true",
        help="save this key's validator relay token, for runs a stand in key the arena names signs",
    )
    add_chain_arguments(token)
    add_common_arguments(token)
    token.set_defaults(handler=_token)

    upload = inner.add_parser(
        "upload", help="sign if needed and send a finished transcript without running again"
    )
    upload.add_argument("--arena", required=True)
    upload.add_argument("--epoch", type=int, required=True)
    upload.add_argument("--transcript", type=Path, required=True)
    upload.add_argument(
        "--for-miner",
        default=os.environ.get("MT_FOR_MINER", ""),
        help="sign as a stand in key the arena names and send for this miner",
    )
    upload.add_argument("--server", default=os.environ.get("MT_SERVER_URL", PUBLIC_SERVER_URL))
    add_chain_arguments(upload)
    add_common_arguments(upload)
    upload.set_defaults(handler=_upload)

    replay = inner.add_parser("replay", help="replay a transcript on the CPU like a validator")
    _add_run_arguments(replay)
    replay.add_argument("--transcript", type=Path, required=True)
    replay.add_argument("--artifact", type=Path, default=None, help="artifact root to replay")
    replay.set_defaults(handler=_replay)

    appeal = inner.add_parser(
        "appeal", help="list the calls the coordinator flagged, or appeal one to be rerun"
    )
    appeal.add_argument("--arena", required=True)
    appeal.add_argument("--epoch", type=int, required=True, help="the epoch of the flagged call")
    appeal.add_argument("--item", default="", help="the flagged item id; lists flags when empty")
    appeal.add_argument("--seq", type=int, default=0, help="the flagged call's sequence number")
    appeal.add_argument("--kind", choices=spotcheck.FLAG_KINDS, default=spotcheck.SPOT_CHECK)
    appeal.add_argument("--server", default=os.environ.get("MT_SERVER_URL", PUBLIC_SERVER_URL))
    add_chain_arguments(appeal)
    add_common_arguments(appeal)
    appeal.set_defaults(handler=_appeal)


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--arena", required=True)
    parser.add_argument("--epoch", type=int, default=None, help="defaults to the open epoch")
    parser.add_argument("--server", default=os.environ.get("MT_SERVER_URL", PUBLIC_SERVER_URL))
    parser.add_argument("--relay", default=os.environ.get("MT_RELAY_URL", ""))
    parser.add_argument(
        "--gpus", default=os.environ.get("MT_GPUS", "0"), help="comma separated indices"
    )
    parser.add_argument("--sandbox-runtime", default=os.environ.get("MT_SANDBOX_RUNTIME", ""))
    parser.add_argument(
        "--slm-memory-share",
        type=float,
        default=float(os.environ.get("MT_SLM_MEMORY_SHARE", "0") or 0),
        help="engine memory share; 0 derives it from the arena budget",
    )
    parser.add_argument("--services-port", type=int, default=9702)
    add_chain_arguments(parser)
    add_common_arguments(parser)


def _show_logs() -> None:
    package = logging.getLogger("microtensor_subnet")
    package.setLevel(logging.INFO)
    package.disabled = False
    for name, found in list(logging.Logger.manager.loggerDict.items()):
        if isinstance(found, logging.Logger) and name.startswith("microtensor_subnet."):
            found.disabled = False
            found.setLevel(logging.NOTSET)


def _epoch_index(server: ServerClient, arena_id: str, wanted: int | None) -> int:
    if wanted is not None:
        return int(wanted)
    arena = server.arena(arena_id)
    current = dict((arena or {}).get("current_epoch") or {})
    if current.get("index") is None:
        raise runner.RunnerError(f"{arena_id} has no current epoch; pass --epoch")
    return int(current["index"])


def _settings(
    args: argparse.Namespace, epoch_index: int, commitment: str = ""
) -> runner.RunnerConfig:
    return runner.RunnerConfig(
        home=Path(args.home),
        arena_id=args.arena,
        epoch_index=epoch_index,
        server_url=args.server,
        relay_url=args.relay or args.server,
        gpus=tuple(g.strip() for g in str(args.gpus).split(",") if g.strip()) or ("0",),
        sandbox_runtime=args.sandbox_runtime,
        slm_memory_share=float(args.slm_memory_share or 0.0),
        host_services_port=int(args.services_port),
        dry_run=bool(getattr(args, "dry_run", False)),
        item_limit=int(getattr(args, "item_limit", 0) or 0),
        runner_digest=os.environ.get(runner.ENV_RUNNER_DIGEST, "").strip(),
        commitment=commitment,
        engine_url=str(getattr(args, "engine_url", "") or ""),
        engine_key=str(getattr(args, "engine_key", "") or ""),
        for_miner=str(getattr(args, "for_miner", "") or ""),
    )


def _commitment(args: argparse.Namespace, config: Any, wallet: Any, hotkey: str) -> str:
    if args.commitment:
        return str(args.commitment)
    saved = Path(args.home) / "reveals" / f"{args.arena}.json"
    try:
        client = open_client(config, wallet)
        found = client.commitments([hotkey]).get(hotkey, "")
    except (ChainError, Exception) as exc:
        log.warning("the chain commitment could not be read: %s", exc)
        found = ""
    if found:
        return str(found)
    if saved.is_file():
        record = json.loads(saved.read_text(encoding="utf-8"))
        if record.get("hotkey") == hotkey and record.get("commitment"):
            return str(record["commitment"])
    raise runner.RunnerError(
        "no commitment found on chain for this hotkey; pass --commitment with the string "
        "mt submit commit printed"
    )


def _stop_on_sigterm() -> None:
    def stop(signum: int, frame: FrameType | None) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        log.warning("stopping; the finished rows are kept, run the same command to continue")
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)


def _print_receipt(upload: runner.Upload, unsent: str = "") -> None:
    print(f"transcript  {upload.transcript_sha256}")
    print(f"saved       {upload.path}")
    if upload.receipt:
        print(f"received    {upload.receipt.get('received_at', '')}")
        print(f"receipt     {upload.receipt.get('receipt_sig', '')}")
    elif unsent:
        print("upload      not sent; this run holds no hotkey to sign it")
        print(f"next        {unsent}")
    else:
        print("upload      skipped (dry run)")


def _token(args: argparse.Namespace) -> int:
    config = chain_config(args)
    wallet = open_wallet(config)
    hotkey = hotkey_address(wallet)
    server = ServerClient(args.server, hotkey, wallet)
    try:
        found = server.relay_token() if args.stand_in else server.miner_relay_token(args.arena)
    except ServerError as exc:
        return fail(str(exc))
    secret = str(found.get("token") or "")
    if not secret:
        return fail(f"the server issued no relay token for {hotkey} in {args.arena}")
    path = runner.relay_token_path(Path(args.home))
    try:
        runner.save_relay_token(path, secret)
    except OSError as exc:
        return fail(str(exc))
    limit = found.get("relay_limit_micros") if args.stand_in else found.get("allowance_micros")
    print(f"hotkey      {hotkey}")
    if not args.stand_in:
        print(f"epoch       {found.get('epoch_index', '')}")
    print(f"allowance   {limit if limit is not None else ''} micros")
    print(f"saved       {path}")
    print("copy it to keys/relay.token under the run's --home; a newer token replaces this one")
    return 0


def _upload(args: argparse.Namespace) -> int:
    config = chain_config(args)
    wallet = open_wallet(config)
    hotkey = hotkey_address(wallet)
    _show_logs()
    target = str(args.for_miner or "").strip()
    server = ServerClient(args.server, hotkey, wallet, for_miner=target)
    try:
        upload = runner.upload_saved(
            Path(args.transcript),
            args.arena,
            int(args.epoch),
            client=server,
            wallet=wallet,
            for_miner=target,
        )
    except (runner.RunnerError, ServerError, OSError, ValueError) as exc:
        return fail(str(exc))
    print(f"epoch       {args.epoch}")
    print(f"items       {upload.items}")
    _print_receipt(upload)
    return 0


def _run(args: argparse.Namespace) -> int:
    config = chain_config(args)
    keyless = str(args.hotkey or "").strip()
    if keyless and args.for_miner:
        return fail("--hotkey runs with no wallet, so it cannot sign for --for-miner")
    wallet = None if keyless else open_wallet(config)
    hotkey = keyless or hotkey_address(wallet)
    _show_logs()
    _stop_on_sigterm()
    target = str(args.for_miner or "")
    server = ServerClient(args.server, hotkey, wallet, for_miner=target)
    try:
        epoch_index = _epoch_index(server, args.arena, args.epoch)
        commitment = _commitment(args, config, wallet, target or hotkey)
        settings = _settings(args, epoch_index, commitment)
        upload = runner.run(settings, client=server, wallet=wallet)
    except (runner.RunnerError, ServerError, DockerError, SandboxError, OSError) as exc:
        return fail(str(exc))
    unsent = (
        ""
        if args.dry_run or not keyless
        else f"mt miner upload --arena {args.arena} --epoch {epoch_index} "
        f"--transcript {upload.path}, where the hotkey is"
    )
    print(f"epoch       {epoch_index}")
    print(f"items       {upload.items}")
    _print_receipt(upload, unsent)
    return 0


def _replay(args: argparse.Namespace) -> int:
    config = chain_config(args)
    wallet = open_wallet(config, required=False)
    hotkey = hotkey_address(wallet) if wallet is not None else ""
    _show_logs()
    server = ServerClient(args.server, hotkey, wallet)
    try:
        epoch_index = _epoch_index(server, args.arena, args.epoch)
        recorded = runner.load_transcript(Path(args.transcript))
        outcome = runner.replay(
            _settings(args, epoch_index),
            client=server,
            recorded=recorded,
            artifact_dir=args.artifact,
        )
    except (runner.RunnerError, ServerError, DockerError, SandboxError, OSError) as exc:
        return fail(str(exc))
    print(f"epoch       {epoch_index}")
    print(f"items       {outcome.items}")
    print(f"calls       {outcome.calls}")
    if outcome.ok:
        print("replay      ok")
        return 0
    print(f"replay      failed: {outcome.reason}")
    return 1


def _appeal(args: argparse.Namespace) -> int:
    config = chain_config(args)
    wallet = open_wallet(config)
    hotkey = hotkey_address(wallet)
    server = ServerClient(args.server, hotkey, wallet)
    try:
        key = items.server_key(server)
        found = spotcheck.fetch(server, args.arena, int(args.epoch), key)
    except (ServerError, RuntimeError) as exc:
        return fail(str(exc))
    if found is None:
        return fail(f"{args.arena} epoch {args.epoch} has no coordinator report")
    flags = found.standing(hotkey)
    if not args.item:
        if not flags:
            print(f"no standing flags for {hotkey} in epoch {args.epoch}")
            return 0
        for flag in flags:
            print(f"{flag.kind:<11} item {flag.item_id}  seq {flag.call_seq}")
        return 0
    if not any(
        f.kind == args.kind and f.item_id == args.item and f.call_seq == int(args.seq)
        for f in flags
    ):
        return fail(f"{args.kind} {args.item}#{args.seq} is not a standing flag for {hotkey}")
    body: dict[str, Any] = {
        "arena_id": args.arena,
        "epoch_index": int(args.epoch),
        "miner_hotkey": hotkey,
        "kind": args.kind,
        "item_id": args.item,
        "call_seq": int(args.seq),
        "filed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    body[spotcheck.SIGNATURE] = sign_bytes(wallet, spotcheck.report_message(body))
    try:
        stored = server.appeal(body)
    except ServerError as exc:
        return fail(str(exc))
    print(f"appealed    {args.kind} {args.item}#{args.seq} of epoch {args.epoch}")
    print(f"received    {stored.get('received_at', '')}")
    print("the coordinator reruns the call; a match lifts the flag")
    return 0
