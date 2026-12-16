"""Read DomainNet official split lists without copying images."""
from collections import Counter
from pathlib import Path

DOMAINS = ('quickdraw', 'clipart', 'sketch', 'painting', 'infograph', 'real')


def read_split(root, domain, split):
    if domain not in DOMAINS:
        raise ValueError(f'Unknown DomainNet domain: {domain}')
    entries = []
    for line in (Path(root) / 'splits' / f'{domain}_{split}.txt').read_text().splitlines():
        name, label = line.rsplit(maxsplit=1)
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or path.parts[0] != domain:
            raise ValueError(f'Invalid DomainNet split path: {name}')
        label = int(label)
        if not 0 <= label < 345:
            raise ValueError(f'Invalid DomainNet label: {label}')
        entries.append((name, label))
    return entries


def common_top_classes(root, count=200):
    """Common train/test coverage; rank classes using pooled training counts only."""
    counts = Counter()
    common = set(range(345))
    for domain in DOMAINS:
        for split in ('train', 'test'):
            entries = read_split(root, domain, split)
            common &= {label for _, label in entries}
            if split == 'train':
                counts.update(label for _, label in entries)
    if len(common) < count:
        raise ValueError(f'Only {len(common)} classes have coverage in every domain/split')
    return sorted(sorted(common, key=lambda label: (-counts[label], label))[:count])


def load_domain(root, domain, class_ids):
    root = Path(root)
    if len(set(class_ids)) != len(class_ids) or not class_ids:
        raise ValueError('DomainNet class_ids must be nonempty and unique')
    mapping = {label: i for i, label in enumerate(class_ids)}
    samples = []
    for split in ('train', 'test'):
        selected = []
        for name, label in read_split(root, domain, split):
            if label not in mapping:
                continue
            path = root / name
            if not path.is_file():
                raise FileNotFoundError(f'DomainNet image not available: {path}')
            selected.append((str(path), mapping[label]))
        if {label for _, label in selected} != set(range(len(class_ids))):
            raise ValueError(f'DomainNet {domain}/{split} has missing selected classes')
        samples.append(selected)
    return tuple(samples)
