"""Load the encoder-only member for a small/medium fixed size job."""
import hashlib
import io
import zipfile

import torch


ENCODER_PREFIXES = ('token.', 'value.', 'time.', 'blocks.', 'norm.')
ARCHITECTURES = {
    'small': {'layers': 4, 'hidden': 256, 'ffn': 1024, 'heads': 8},
    'medium': {'layers': 6, 'hidden': 384, 'ffn': 1536, 'heads': 8},
}


def size_encoder(architecture, archive, job):
    item = job['size_encoder_asset']
    size, arm, seed = (job[field] for field in ('size', 'arm', 'seed'))
    config = ARCHITECTURES[size]
    member = f'{size}__{arm}_{seed}.pt'
    if (item['member'] != member or job['width'] != config['hidden'] * 2
            or item['original_checkpoint_sha256'] != job['checkpoint_sha256']):
        raise ValueError('SIZE_ENCODER_BINDING_MISMATCH')
    with zipfile.ZipFile(archive) as bundle:
        info = bundle.getinfo(member)
        if info.file_size != item['member_bytes'] or info.file_size > 100 * 1024 * 1024:
            raise ValueError('SIZE_ENCODER_MEMBER_SIZE_MISMATCH')
        payload = bundle.read(info)
    if hashlib.sha256(payload).hexdigest() != item['member_sha256']:
        raise ValueError('SIZE_ENCODER_MEMBER_INTEGRITY_FAILURE')
    model = architecture(**config)
    keys = set(model.state_dict())
    expected = {key for key in keys if key.startswith(ENCODER_PREFIXES)}
    tensors = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    if set(tensors) != expected or any(t.dtype != torch.float32 for t in tensors.values()):
        raise ValueError('SIZE_ENCODER_TENSOR_ALLOWLIST_MISMATCH')
    missing, unexpected = model.load_state_dict(tensors, strict=False)
    if set(missing) != keys - expected or unexpected:
        raise ValueError('SIZE_ENCODER_STATE_MISMATCH')
    return model.eval().requires_grad_(False)
