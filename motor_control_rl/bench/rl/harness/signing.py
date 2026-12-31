"""可信端结果认证；派生密钥仅存在于内存。"""
import hashlib
import hmac
import json


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def results_key():
    from tasks.generators.common import reference_secret
    return hmac.new(reference_secret(), b"r2m2-results-signing", hashlib.sha256).digest()


def signature(record, manifest_hash, key):
    payload = {k: v for k, v in record.items() if k != "sig"}
    return hmac.new(key, canonical(dict(record=payload, run_manifest_hash=manifest_hash)),
                    hashlib.sha256).hexdigest()


def sign(record, manifest_hash, key, previous):
    record = {**record, "previous_sig": previous}
    return {**record, "sig": signature(record, manifest_hash, key)}


def verify(record, manifest_hash, key, previous):
    if (not isinstance(record, dict) or not isinstance(record.get("sig"), str)
            or record.get("previous_sig") != previous
            or not hmac.compare_digest(record["sig"], signature(record, manifest_hash, key))):
        raise ValueError("结果签名校验失败；拒绝续跑")


def chain_digest(rows):
    chain = bytes(32)
    for row in rows:
        chain = hashlib.sha256(chain + bytes.fromhex(row["sig"])).digest()
    return chain.hex()
