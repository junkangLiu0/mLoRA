import os
import numpy as np
from torchvision import datasets, transforms
from utils.toolkit import split_images_labels
from PIL import Image
import torch
from pathlib import Path
import logging


def _read_raw_imagefolder(data, root):
    """Split each raw class in memory; never move shared source images."""
    dataset = datasets.ImageFolder(str(root))
    seed = data.args.get('seed', 1993)
    if isinstance(seed, (list, tuple)):
        seed = seed[0]
    rng = np.random.RandomState(int(seed))
    train, test = [], []
    for label in range(len(dataset.classes)):
        samples = [sample for sample in dataset.samples if sample[1] == label]
        if len(samples) < 2:
            raise ValueError(f'{root}: class {dataset.classes[label]} needs at least two images')
        order = rng.permutation(len(samples))
        boundary = max(1, min(len(samples) - 1, int(0.8 * len(samples))))
        train.extend(samples[i] for i in order[:boundary])
        test.extend(samples[i] for i in order[boundary:])
    data.train_data, data.train_targets = split_images_labels(train)
    data.test_data, data.test_targets = split_images_labels(test)
    logging.info('Raw %s: seeded per-class 80/20 split (%d train, %d test); source files preserved',
                 root, len(train), len(test))

class iData(object):
    train_trsf = []
    test_trsf = []
    common_trsf = []
    class_order = None

def build_transform(is_train, args):
    input_size = 224
    resize_im = input_size > 32
    if is_train:
        scale = (0.05, 1.0)
        ratio = (3. / 4., 4. / 3.)
        
        transform = [
            transforms.RandomResizedCrop(input_size, scale=scale, ratio=ratio),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ]
        return transform

    t = []
    if resize_im:
        size = int((256 / 224) * input_size)
        t.append(
            transforms.Resize(size, interpolation=3),  # to maintain same ratio w.r.t. 224 images
        )
        t.append(transforms.CenterCrop(input_size))
    t.append(transforms.ToTensor())
    
    # return transforms.Compose(t)
    return t

class iCUB(iData):
    use_path = True
    train_trsf=build_transform(True, None)
    test_trsf=build_transform(False, None)
    common_trsf = [    ]

    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"

        root = Path(self.args['data_path'])
        if not (root / 'train').is_dir():
            candidates = (root, root / 'CUB_200_2011', root.parent / 'CUB_200_2011')
            raw = next((p for p in candidates if (p / 'train_test_split.txt').is_file()), None)
            if raw is None:
                raise FileNotFoundError(f'{root}: expected train/val or official CUB_200_2011 metadata')
            def read_pairs(filename):
                return dict(line.strip().split(maxsplit=1)
                            for line in (raw / filename).read_text().splitlines() if line.strip())
            images = read_pairs('images.txt')
            labels = read_pairs('image_class_labels.txt')
            splits = read_pairs('train_test_split.txt')
            train, test = [], []
            for image_id, relative_path in images.items():
                sample = (str(raw / 'images' / relative_path), int(labels[image_id]) - 1)
                (train if splits[image_id] == '1' else test).append(sample)
            self.train_data, self.train_targets = split_images_labels(train)
            self.test_data, self.test_targets = split_images_labels(test)
            logging.info('Official CUB split: %d train, %d test', len(train), len(test))
            return

        train_dset = datasets.ImageFolder(os.path.join(self.args['data_path'], 'train'))
        test_dset = datasets.ImageFolder(os.path.join(self.args['data_path'], 'val'))

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)

class iCIFAR10(iData):
    use_path = False
    train_trsf = [
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ]

    test_trsf = [
        transforms.Resize(224),
        transforms.ToTensor()
        ]
    common_trsf = [
        transforms.Normalize(
            mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)
        ),
    ]

    class_order = np.arange(10).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(10).tolist()
        self.class_order = class_order

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR10(self.args['data_path'], train=True, download=True)
        test_dataset = datasets.cifar.CIFAR10(self.args['data_path'], train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )


class iCIFAR100(iData):
    use_path = False
    train_trsf=build_transform(True, None)
    test_trsf=build_transform(False, None)
    common_trsf = []
    class_order = np.arange(100).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(100).tolist()
        self.class_order = class_order

    def download_data(self):
        train_dataset = datasets.cifar.CIFAR100(self.args['data_path'], train=True, download=True)
        test_dataset = datasets.cifar.CIFAR100(self.args['data_path'], train=False, download=True)
        self.train_data, self.train_targets = train_dataset.data, np.array(
            train_dataset.targets
        )
        self.test_data, self.test_targets = test_dataset.data, np.array(
            test_dataset.targets
        )

class iIMAGENET_R(iData):
    use_path = True
    train_trsf=build_transform(True, None)
    test_trsf=build_transform(False, None)
    common_trsf = []

    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        # load splits from config file
        root = Path(self.args['data_path'])
        if not (root / 'train').is_dir():
            _read_raw_imagefolder(self, root)
            return
        if not (root / 'test').is_dir():
            raise FileNotFoundError(f'{root}: train exists but test is missing')
        train_data_config = datasets.ImageFolder(os.path.join(self.args['data_path'], 'train')).samples
        test_data_config = datasets.ImageFolder(os.path.join(self.args['data_path'], 'test')).samples
        self.train_data = np.array([config[0] for config in train_data_config])
        self.train_targets = np.array([config[1] for config in train_data_config])
        self.test_data = np.array([config[0] for config in test_data_config])
        self.test_targets = np.array([config[1] for config in test_data_config])


class iIMAGENET_A(iData):
    use_path = True
    train_trsf=build_transform(True, None)
    test_trsf=build_transform(False, None)
    common_trsf = []

    class_order = np.arange(200).tolist()

    def __init__(self, args):
        self.args = args
        class_order = np.arange(200).tolist()
        self.class_order = class_order

    def download_data(self):
        # assert 0, "You should specify the folder of your dataset"
        train_dir = os.path.join(self.args['data_path'], 'train')
        test_dir = os.path.join(self.args['data_path'], 'val')

        if not os.path.isdir(train_dir):
            _read_raw_imagefolder(self, self.args['data_path'])
            return

        train_dset = datasets.ImageFolder(train_dir)
        test_dset = datasets.ImageFolder(test_dir)

        self.train_data, self.train_targets = split_images_labels(train_dset.imgs)
        self.test_data, self.test_targets = split_images_labels(test_dset.imgs)


class iDOMAINNET(iData):
    """Non-destructive ImageFolder loader for the 10-session DomainNet split.

    The 10S benchmark uses the first ``num_classes`` sorted class folders and
    class-incremental sessions (20 classes per session in the supplied
    configs).  If train/test folders already exist they are read directly;
    otherwise an 80/20 per-class split is created in memory.
    """
    use_path = True
    train_trsf = build_transform(True, None)
    test_trsf = build_transform(False, None)
    common_trsf = []

    def __init__(self, args):
        self.args = args
        self.num_classes = int(args.get('domainnet_classes', 200))
        self.class_order = np.arange(self.num_classes).tolist()

    def download_data(self):
        root = self.args['data_path']
        if self.args.get('domainnet_domain'):
            from utils.domainnet_official import load_domain, common_top_classes
            class_ids = self.args.get('domainnet_class_ids')
            if class_ids is None:
                class_ids = common_top_classes(root, self.num_classes)
            if len(class_ids) != self.num_classes:
                raise ValueError('domainnet_class_ids length must equal domainnet_classes')
            train_samples, test_samples = load_domain(
                root, self.args['domainnet_domain'], class_ids)
            self.train_data, self.train_targets = split_images_labels(train_samples)
            self.test_data, self.test_targets = split_images_labels(test_samples)
            return
        train_root = os.path.join(root, 'train')
        test_root = os.path.join(root, 'test')
        val_root = os.path.join(root, 'val')
        if os.path.isdir(train_root) and os.path.isdir(test_root):
            train_dset = datasets.ImageFolder(train_root)
            test_dset = datasets.ImageFolder(test_root)
            train_samples = [(p, y) for p, y in train_dset.samples if y < self.num_classes]
            test_samples = [(p, y) for p, y in test_dset.samples if y < self.num_classes]
            self.train_data, self.train_targets = split_images_labels(train_samples)
            self.test_data, self.test_targets = split_images_labels(test_samples)
            return
        if os.path.isdir(train_root) and os.path.isdir(val_root):
            train_dset = datasets.ImageFolder(train_root)
            test_dset = datasets.ImageFolder(val_root)
            train_samples = [(p, y) for p, y in train_dset.samples if y < self.num_classes]
            test_samples = [(p, y) for p, y in test_dset.samples if y < self.num_classes]
            self.train_data, self.train_targets = split_images_labels(train_samples)
            self.test_data, self.test_targets = split_images_labels(test_samples)
            return
        if not os.path.isdir(root):
            raise FileNotFoundError(f'DomainNet root does not exist: {root}')
        dset = datasets.ImageFolder(root)
        classes = dset.classes[:self.num_classes]
        class_ids = set(range(len(classes)))
        seed = self.args.get('seed', 1993)
        if isinstance(seed, (list, tuple)):
            seed = seed[0]
        rng = np.random.RandomState(int(seed))
        train, test = [], []
        for class_id, class_name in enumerate(classes):
            paths = [p for p, y in dset.samples if y == class_id]
            if not paths:
                continue
            order = rng.permutation(len(paths))
            split = max(1, int(round(0.8 * len(paths))))
            train.extend((paths[i], class_id) for i in order[:split])
            test.extend((paths[i], class_id) for i in order[split:])
        if len(class_ids) != self.num_classes:
            raise ValueError(f'DomainNet expected {self.num_classes} classes, found {len(classes)}')
        self.train_data, self.train_targets = split_images_labels(train)
        self.test_data, self.test_targets = split_images_labels(test)

def jpg_image_to_array(image_path):
    """
    Loads JPEG image into 3D Numpy array of shape 
    (width, height, channels)
    """
    with Image.open(image_path) as image:      
        image = image.convert('RGB')
        im_arr = np.fromstring(image.tobytes(), dtype=np.uint8)
        im_arr = im_arr.reshape((image.size[1], image.size[0], 3))                                   
    return im_arr


class iCars196(iCUB):
    """Stanford Cars official train/test split exported as train/val folders."""
    def __init__(self, args):
        self.args = args
        self.class_order = list(range(196))


class iOfficeHome(iCUB):
    """OfficeHome as CIL over 65 categories, pooling the four domains.

    A deterministic 70/30 split is made within each domain/category.
    This is explicitly CIL, not the paper's separate DIL protocol.
    """
    def __init__(self, args):
        self.args = args
        self.class_order = list(range(65))

    def download_data(self):
        from pathlib import Path
        root = Path(self.args['data_path'])
        domains = ['Art', 'Clipart', 'Product', 'Real_World']
        categories = sorted(p.name for p in (root / 'Art').iterdir() if p.is_dir())
        if len(categories) != 65:
            raise ValueError('OfficeHome must contain 65 categories per domain')
        train, test = [], []
        rng = np.random.RandomState(int(self.args.get('seed', 1993)))
        for domain in domains:
            for label, category in enumerate(categories):
                images = sorted(p for p in (root / domain / category).iterdir()
                                if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
                order = rng.permutation(len(images))
                cutoff = int(len(images) * .7)
                train.extend((str(images[i]), label) for i in order[:cutoff])
                test.extend((str(images[i]), label) for i in order[cutoff:])
        self.train_data, self.train_targets = split_images_labels(train)
        self.test_data, self.test_targets = split_images_labels(test)
