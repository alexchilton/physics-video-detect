"""C2PA content credentials by hand (provenance notebook 01), on c2pa-python 0.39.

A C2PA manifest is a signed claim stored inside the file (JPEG: APP11 segments holding JUMBF boxes).
The claim lists assertions (what was done: created, cropped, AI-generated) and a hard-binding hash of
the image bytes; the signature covers the claim and is made with a key whose certificate chain says who
signed. A validator checks three things: the hashes (is this the file that was signed?), the signature
(was the claim signed by this key?) and the certificate (is the signer on a trust list?).

The certificates here are made on the spot for teaching: a test root CA and one signing certificate.
They are on no trust list, so every "valid" result below also says `signingCredential.untrusted`.
"""
from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path

CAPTURE = "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"
AI_MADE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"


def test_chain(signer_name: str = "Tutorial Camera") -> tuple[bytes, bytes]:
    """A two-level ES256 chain (root CA -> signing certificate), valid for 90 days. Returns (chain PEM, key PEM)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = dt.datetime.now(dt.timezone.utc)

    def name(cn):
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn), x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Tutorial Test")])

    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = (x509.CertificateBuilder().subject_name(name("Tutorial Root CA")).issuer_name(name("Tutorial Root CA"))
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=365))
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
          .sign(ca_key, hashes.SHA256()))
    key = ec.generate_private_key(ec.SECP256R1())
    leaf = (x509.CertificateBuilder().subject_name(name(signer_name)).issuer_name(ca.subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=90))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    chain = leaf.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(serialization.Encoding.PEM)
    pkey = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return chain, pkey


def signer(chain: bytes, key: bytes):
    import c2pa
    return c2pa.Signer.from_info(c2pa.C2paSignerInfo(c2pa.C2paSigningAlg.ES256, chain, key, None))


def sign(src: Path, dst: Path, sgn, actions: list[dict], parent: Path | None = None, title: str | None = None) -> Path:
    """Embed a signed manifest with these actions into a copy of `src`. With `parent`, the signed file
    `parent` is recorded as the ingredient this one was made from (its manifest becomes part of the history)."""
    import c2pa
    if parent is not None:      # C2PA 2.x: an edit must start with "opened", pointing at the ingredient it opened
        actions = [{"action": "c2pa.opened", "parameters": {"ingredientIds": ["parent"]}}] + list(actions)
    manifest = {"claim_generator_info": [{"name": "pvd-tutorial", "version": "0.1"}], "title": title or Path(dst).name,
                "format": "image/jpeg", "assertions": [{"label": "c2pa.actions", "data": {"actions": actions}}]}
    b = c2pa.Builder(json.dumps(manifest))
    if parent is not None:
        with open(parent, "rb") as f:
            b.add_ingredient({"title": Path(parent).name, "relationship": "parentOf", "label": "parent"}, "image/jpeg", f)
    with open(src, "rb") as s, open(dst, "wb") as d:
        b.sign(sgn, "image/jpeg", s, d)
    return Path(dst)


def check(path: Path) -> dict:
    """What a validator reports: state (Valid / Invalid / no credential), the status codes, how many manifests,
    the active manifest's actions and digital source type, and who signed it."""
    import c2pa
    try:
        j = json.loads(c2pa.Reader(str(path)).json())
    except Exception as e:                                         # no JUMBF at all
        return {"state": "no credential", "codes": type(e).__name__.removeprefix("_C2pa"), "manifests": 0, "actions": "", "source": "", "signer": ""}
    act = j["manifests"].get(j.get("active_manifest"), {})
    acts = [a for asr in act.get("assertions", []) if asr.get("label", "").startswith("c2pa.actions")
            for a in asr.get("data", {}).get("actions", [])]
    return {"state": j.get("validation_state"),
            "codes": ", ".join(sorted({v.get("code") for v in (j.get("validation_status") or [])})),
            "manifests": len(j.get("manifests", {})),
            "actions": ", ".join(a.get("action", "").replace("c2pa.", "") for a in acts),
            "source": next((a.get("digitalSourceType", "").rsplit("/", 1)[-1] for a in acts if a.get("digitalSourceType")), ""),
            "signer": act.get("signature_info", {}).get("common_name", "")}


def _segments(data: bytes):
    """JPEG marker segments before the scan: (marker, start, end). Stops at SOS (0xDA)."""
    i = 2
    while i < len(data) - 4 and data[i] == 0xFF:
        m = data[i + 1]
        if m == 0xDA:
            return
        n = int.from_bytes(data[i + 2:i + 4], "big")
        yield m, i, i + 2 + n
        i += 2 + n


def strip_c2pa(src: Path, dst: Path) -> Path:
    """Remove every APP11 (0xFFEB) segment, i.e. the whole manifest store; image bytes untouched."""
    data = Path(src).read_bytes()
    keep, last = [data[:2]], 2
    for m, a, b in _segments(data):
        keep.append(data[last:a] if m == 0xEB else data[last:b])
        last = b
    keep.append(data[last:])
    Path(dst).write_bytes(b"".join(keep))
    return Path(dst)


def transplant(signed: Path, target: Path, dst: Path) -> Path:
    """Copy the manifest store (APP11 segments) of `signed` into `target`, right after its SOI: the
    credential of one picture glued onto another."""
    s, t = Path(signed).read_bytes(), Path(target).read_bytes()
    app11 = b"".join(s[a:b] for m, a, b in _segments(s) if m == 0xEB)
    Path(dst).write_bytes(t[:2] + app11 + t[2:])
    return Path(dst)


def app11_bytes(path: Path) -> int:
    d = Path(path).read_bytes()
    return sum(b - a for m, a, b in _segments(d) if m == 0xEB)
