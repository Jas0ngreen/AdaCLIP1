import os
from .mvtec import MVTEC_CLS_NAMES, MVTecDataset, MVTEC_ROOT
from .visa import VISA_CLS_NAMES, VisaDataset, VISA_ROOT
from .mpdd import MPDD_CLS_NAMES, MPDDDataset, MPDD_ROOT
from .btad import BTAD_CLS_NAMES, BTADDataset, BTAD_ROOT
from .sdd import SDD_CLS_NAMES, SDDDataset, SDD_ROOT
from .dagm import DAGM_CLS_NAMES, DAGMDataset, DAGM_ROOT
from .dtd import DTD_CLS_NAMES, DTDDataset, DTD_ROOT
from .isic import ISIC_CLS_NAMES, ISICDataset, ISIC_ROOT
from .colondb import ColonDB_CLS_NAMES, ColonDBDataset, ColonDB_ROOT
from .clinicdb import ClinicDB_CLS_NAMES, ClinicDBDataset, ClinicDB_ROOT
from .tn3k import TN3K_CLS_NAMES, TN3KDataset, TN3K_ROOT
from .headct import HEADCT_CLS_NAMES, HEADCTDataset, HEADCT_ROOT
from .brain_mri import BrainMRI_CLS_NAMES, BrainMRIDataset, BrainMRI_ROOT
from .br35h import Br35h_CLS_NAMES, Br35hDataset, Br35h_ROOT
from torch.utils.data import ConcatDataset

DEFAULT_SOURCE_VAL_CLASSES = {
    'mvtec': ['carpet', 'metal_nut', 'pill'],
    'visa': ['candle', 'pcb1', 'cashew'],
    'dagm': ['Class1', 'Class2'],
    'dtd': ['Blotchy_099', 'Mesh_114'],
    'mpdd': ['bracket_black', 'tubes'],
}

dataset_dict = {
    'br35h': (Br35h_CLS_NAMES, Br35hDataset, Br35h_ROOT),
    'brain_mri': (BrainMRI_CLS_NAMES, BrainMRIDataset, BrainMRI_ROOT),
    'btad': (BTAD_CLS_NAMES, BTADDataset, BTAD_ROOT),
    'clinicdb': (ClinicDB_CLS_NAMES, ClinicDBDataset, ClinicDB_ROOT),
    'colondb': (ColonDB_CLS_NAMES, ColonDBDataset, ColonDB_ROOT),
    'dagm': (DAGM_CLS_NAMES, DAGMDataset, DAGM_ROOT),
    'dtd': (DTD_CLS_NAMES, DTDDataset, DTD_ROOT),
    'headct': (HEADCT_CLS_NAMES, HEADCTDataset, HEADCT_ROOT),
    'isic': (ISIC_CLS_NAMES, ISICDataset, ISIC_ROOT),
    'mpdd': (MPDD_CLS_NAMES, MPDDDataset, MPDD_ROOT),
    'mvtec': (MVTEC_CLS_NAMES, MVTecDataset, MVTEC_ROOT),
    'sdd': (SDD_CLS_NAMES, SDDDataset, SDD_ROOT),
    'tn3k': (TN3K_CLS_NAMES, TN3KDataset, TN3K_ROOT),
    'visa': (VISA_CLS_NAMES, VisaDataset, VISA_ROOT),
}


def get_data(dataset_type_list, transform, target_transform, training):
    if not isinstance(dataset_type_list, list):
        dataset_type_list = [dataset_type_list]

    dataset_cls_names_list = []
    dataset_instance_list = []
    dataset_root_list = []
    for dataset_type in dataset_type_list:
        if dataset_dict.get(dataset_type, ''):
            dataset_cls_names, dataset_instance, dataset_root = dataset_dict[dataset_type]
            dataset_instance = dataset_instance(
                clsnames=dataset_cls_names,
                transform=transform,
                target_transform=target_transform,
                training=training
            )

            dataset_cls_names_list.append(dataset_cls_names)
            dataset_instance_list.append(dataset_instance)
            dataset_root_list.append(dataset_root)

        else:
            print(f'Only support {list(dataset_dict.keys())}, but entered {dataset_type}...')
            raise NotImplementedError

    if len(dataset_type_list) > 1:
        dataset_instance = ConcatDataset(dataset_instance_list)
        dataset_cls_names = dataset_cls_names_list
        dataset_root = dataset_root_list
    else:
        dataset_instance = dataset_instance_list[0]
        dataset_cls_names = dataset_cls_names_list[0]
        dataset_root = dataset_root_list[0]

    return dataset_cls_names, dataset_instance, dataset_root


def resolve_default_val_classes(dataset_type_list):
    if not isinstance(dataset_type_list, (list, tuple)):
        dataset_type_list = [dataset_type_list]
    val_classes = []
    for ds_name in dataset_type_list:
        if ds_name in DEFAULT_SOURCE_VAL_CLASSES:
            val_classes.extend(DEFAULT_SOURCE_VAL_CLASSES[ds_name])
    return val_classes


def get_source_split_data(dataset_type_list, val_cls_names, transform, target_transform):
    """Category-disjoint Source-Train / Source-Val split with zero augmentation leakage."""
    if not isinstance(dataset_type_list, (list, tuple)):
        dataset_type_list = [dataset_type_list]

    if not val_cls_names:
        val_cls_names = resolve_default_val_classes(dataset_type_list)
    if not val_cls_names:
        raise ValueError(
            f"No default source validation classes defined for {dataset_type_list}; "
            "specify --source_val_classes explicitly."
        )

    requested_val = set(val_cls_names)
    matched_val = set()
    train_cls_flat = []
    val_cls_flat = []
    train_instances = []
    val_instances = []
    roots = []
    train_paths = set()
    val_paths = set()

    for dataset_type in dataset_type_list:
        if dataset_type not in dataset_dict:
            raise ValueError(
                f"Unsupported dataset '{dataset_type}'. Supported: {sorted(dataset_dict.keys())}"
            )
        all_cls, DatasetCls, root = dataset_dict[dataset_type]
        roots.append(root)
        cur_val = [c for c in all_cls if c in requested_val]
        cur_train = [c for c in all_cls if c not in requested_val]
        matched_val.update(cur_val)

        if cur_train:
            train_ds = DatasetCls(
                clsnames=cur_train,
                transform=transform,
                target_transform=target_transform,
                training=True,
            )
            for item in train_ds.data_all:
                train_paths.add(os.path.abspath(os.path.join(train_ds.root, item['img_path'])))
            train_instances.append(train_ds)
            train_cls_flat.extend(cur_train)

        if cur_val:
            val_ds = DatasetCls(
                clsnames=cur_val,
                transform=transform,
                target_transform=target_transform,
                aug_rate=0.0,
                training=False,
            )
            for item in val_ds.data_all:
                val_paths.add(os.path.abspath(os.path.join(val_ds.root, item['img_path'])))
            val_instances.append(val_ds)
            val_cls_flat.extend(cur_val)

    unmatched = requested_val - matched_val
    if unmatched:
        raise ValueError(
            f"Requested --source_val_classes not found in {dataset_type_list}: {sorted(unmatched)}"
        )
    if not train_instances or not val_instances:
        raise ValueError(
            "Source-Train and Source-Val must both be non-empty after category split"
        )
    overlap = train_paths & val_paths
    if overlap:
        raise RuntimeError(f"Leakage detected: {len(overlap)} overlapping paths between Source-Train and Source-Val")

    train_dataset = ConcatDataset(train_instances) if len(train_instances) > 1 else train_instances[0]
    val_dataset = ConcatDataset(val_instances) if len(val_instances) > 1 else val_instances[0]

    return {
        'train_cls_names': train_cls_flat,
        'val_cls_names': val_cls_flat,
        'train_data': train_dataset,
        'val_data': val_dataset,
        'roots': roots,
    }
