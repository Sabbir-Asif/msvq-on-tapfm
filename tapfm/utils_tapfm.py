"""Shared pieces of the TAPFM-MSVQ pipeline: H-Optimus-0 loading, the one-slide-at-a-time tile dataset, the
class-weighted MIL loss, checkpointing and the evaluation metrics."""
import json
import os
import random

import numpy as np
import openslide
import pandas as pd
import PIL.Image as Image
import timm
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data.dataloader import default_collate

import extra_transforms

# H-Optimus-0's normalization (its model card); training and inference both use it
HOPT_MEAN, HOPT_STD = (0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517)


def get_pfm():
    """H-Optimus-0 (ViT-g/14, 1536-d, 4 registers) with its pretrained weights from the HuggingFace hub."""
    return timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True, init_values=1e-5,
                             dynamic_img_size=False)

def load_checkpoint(ckp_path, model, device, model_type='tile'):
    """Load checkpoint correctly based on model type"""
    if not os.path.isfile(ckp_path):
        raise FileNotFoundError(f"No checkpoint found at {ckp_path}")
        
    print(f"Loading checkpoint from {ckp_path}")
    checkpoint = torch.load(ckp_path, map_location=device)
    
    try:
        if model_type == 'tile':
            # For tile model, load from 'tile_model' key
            model.load_state_dict(checkpoint['tile_model'], strict=True)
        else:
            # For slide model, load the state dict directly
            model.load_state_dict(checkpoint['slide_model'], strict=True)
        print(f"Successfully loaded {model_type} model from {ckp_path}")
    except Exception as e:
        raise RuntimeError(f"Failed to load {model_type} model: {str(e)}")
    
    return model


# Add a custom JSON encoder to handle numpy types
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


class SlideCache:
    """LRU cache for slide objects to minimize memory usage"""
    def __init__(self, slides_dir_path, max_slides=2):
        self.slides_dir_path = slides_dir_path
        self.max_slides = max_slides
        self.cache = {}  # Map slide_name to OpenSlide object
        self.lru_order = []  # Tracks least recently used slides
    
    def get_slide(self, slide_name):
        """Get an OpenSlide object, loading if necessary"""
        if slide_name in self.cache:
            # Update LRU order
            self.lru_order.remove(slide_name)
            self.lru_order.append(slide_name)
            return self.cache[slide_name]
        
        # Load the slide
        slide_path = os.path.join(self.slides_dir_path, f'{slide_name}.svs')
        slide_obj = openslide.OpenSlide(slide_path)
        
        # Manage cache size
        if len(self.cache) >= self.max_slides:
            oldest = self.lru_order.pop(0)
            # Explicitly close the slide object to free resources
            self.cache[oldest].close()
            del self.cache[oldest]
        
        # Add to cache
        self.cache[slide_name] = slide_obj
        self.lru_order.append(slide_name)
        
        return slide_obj
    
    def clear(self):
        """Clear all slides from cache"""
        for slide_name in self.cache:
            self.cache[slide_name].close()
        self.cache = {}
        self.lru_order = []


class WSIDataloader:
    """Dataloader that processes one WSI at a time"""
    def __init__(self, 
                dataset,  # Reference to parent dataset
                batch_size=16,
                num_workers=4,
                pin_memory=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.current_slide_idx = -1
        self.current_loader = None
    
    def __iter__(self):
        self.current_slide_idx = -1
        return self
    
    def __next__(self):
        self.current_slide_idx += 1
        if self.current_slide_idx >= len(self.dataset.dfs):
            raise StopIteration
        
        # Create a single-slide dataloader
        self.dataset.prepare_slide(self.current_slide_idx)
        
        # Return slide index and tile batch
        tiles = self.dataset.get_slide_tiles()
        if self.batch_size < len(tiles):
            # Process in batches if there are too many tiles
            batches = []
            for i in range(0, len(tiles), self.batch_size):
                batch_tiles = tiles[i:i+self.batch_size]
                batches.append(default_collate(batch_tiles))
            return self.current_slide_idx, batches
        else:
            # Process all tiles at once if they fit in memory
            return self.current_slide_idx, [default_collate(tiles)]
    
    def __len__(self):
        return len(self.dataset.dfs)


class SlideSequentialDataset:
    """Memory-efficient dataset that processes one slide at a time"""
    def __init__(self, 
                 k,                          # Tiles per slide
                 splits_csv_path,            # Path to CSV with slide metadata
                 tile_coords_csv_path,       # Path to CSV with tile coordinates
                 slides_dir_path,            # Directory containing slide files
                 set_type='train',           # train/val/test
                 tilesize=224,               # Tile size in pixels
                 seed=1634,                  # Random seed
                 target_list=None,           # List of target column names
                 max_cached_slides=2):       # Maximum slides to keep in memory

        print("\nInitializing SlideSequentialDataset...")
        print(f"Reading splits from: {splits_csv_path}")

        # Read slide metadata (in a seeded random order)
        self.dfs = pd.read_csv(splits_csv_path)
        self.dfs = self.dfs.sample(n=len(self.dfs), random_state=seed).reset_index(drop=True)
        print(f"Total slides in manifest: {len(self.dfs)}")
        
        # Filter by set type
        print(f"\nFiltering for set_type: {set_type}")
        self.dfs = self.dfs[self.dfs.set==set_type].reset_index(drop=True)
        print(f"Slides after set filtering: {len(self.dfs)}")
        
        # Read tile coordinates
        print(f"\nReading tile coordinates from: {tile_coords_csv_path}")
        self.dft_master = pd.read_csv(tile_coords_csv_path)
        print(f"Total entries in tile coordinates: {len(self.dft_master)}")
        
        # Filter slides with no tiles
        valid_slides = self.dfs[self.dfs.slide_id.isin(self.dft_master.slide_id)].slide_id.values
        if len(valid_slides) < len(self.dfs):
            print(f"\nWarning: Removing {len(self.dfs) - len(valid_slides)} slides with no tiles")
            self.dfs = self.dfs[self.dfs.slide_id.isin(valid_slides)].reset_index(drop=True)
        
        # Filter tile coordinates
        self.dft_master = self.dft_master[self.dft_master.slide_id.isin(self.dfs.slide_id)].reset_index(drop=True)
        
        print(f"\nRemaining slides after filtering: {len(self.dfs)}")
        print(f"Remaining tile entries: {len(self.dft_master)}")
        
        if len(self.dfs) == 0:
            raise ValueError("No valid slides remaining after filtering!")
        
        # Store parameters
        self.k = k
        self.current_slide_idx = -1
        self.current_slide_tiles = None
        self.tilesize = tilesize
        self.seed = seed
        self.slides_dir_path = slides_dir_path
        self.target_list = target_list
        self.nslides = len(self.dfs)
        
        # Initialize slide cache
        self.slide_cache = SlideCache(slides_dir_path, max_slides=max_cached_slides)
        
        # Initialize transforms (augmentation, then H-Optimus-0's normalization)
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            extra_transforms.RandomRectRotation(),
            extra_transforms.GaussianBlur(),
            transforms.ToTensor(),
            transforms.Normalize(mean=HOPT_MEAN, std=HOPT_STD)
        ])
        
        # Create dataloader
        self.loader = WSIDataloader(self, batch_size=k//2)  # Process half k tiles at once
    
    def makeData(self, epoch):
        """Regenerate data for a new epoch"""
        np.random.seed(self.seed + epoch)
        random.seed(self.seed + epoch)
        
        # Reshuffle slides
        self.dfs = self.dfs.sample(frac=1, random_state=self.seed+epoch).reset_index(drop=True)
        
        # Clear slide cache
        self.slide_cache.clear()
        
        print(f"Prepared dataset for epoch {epoch} with {len(self.dfs)} slides")
    
    def prepare_slide(self, slide_idx):
        """Prepare tile data for a specific slide"""
        self.current_slide_idx = slide_idx
        row = self.dfs.iloc[slide_idx]
        
        # Get tile data for this slide
        slide_tiles = self.dft_master[self.dft_master.slide_id == row.slide_id]
        
        # Sample k tiles (or with replacement if fewer than k are available)
        if len(slide_tiles) >= self.k:
            slide_tiles = slide_tiles.sample(n=self.k, random_state=self.seed+slide_idx)
        else:
            slide_tiles = slide_tiles.sample(n=self.k, replace=True, random_state=self.seed+slide_idx)
        
        self.current_slide_tiles = slide_tiles
    
    def get_slide_tiles(self):
        """Get processed tiles for the current slide"""
        if self.current_slide_tiles is None:
            raise ValueError("No slide prepared. Call prepare_slide first.")
        
        row = self.dfs.iloc[self.current_slide_idx]
        slide_name = row.slide
        
        # Get slide object from cache
        slide_obj = self.slide_cache.get_slide(slide_name)
        
        # Process all tiles for this slide
        tiles = []
        for i, tile_row in self.current_slide_tiles.iterrows():
            size = int(np.round(self.tilesize * tile_row.mult))
            
            # Extract tile from slide
            img = Image.fromarray(np.array(slide_obj.read_region(
                location=(int(tile_row.x), int(tile_row.y)), 
                size=(size, size), 
                level=0
            ))).convert('RGB')
            
            # Resize if necessary
            if tile_row.mult != 1:
                img = img.resize((self.tilesize, self.tilesize), Image.LANCZOS)
            
            # Apply transformations
            img = self.transform(img)
            tiles.append(img)
        
        return tiles
    
    def get_target(self, slide_idx):
        """Get target for a specific slide"""
        row = self.dfs.iloc[slide_idx]
        # Return a tensor with all binary target values
        target_vector = torch.tensor([int(row[col]) for col in self.target_list], dtype=torch.float)
        return target_vector
    
    def __len__(self):
        return len(self.dfs)
    
    def get_dataloader(self):
        """Get a dataloader that processes one slide at a time"""
        return self.loader


def smooth_labels(targets, epsilon=0.1):
    """Apply label smoothing to targets"""
    return targets * (1 - epsilon) + epsilon / 2


class WeightedCrossEntropyMILLoss(nn.Module):
    """
    Weighted Cross Entropy Loss for Multiple Instance Learning.
    Applies alpha weighting for positive/negative balance and class weights for multi-class combination.
    """
    def __init__(self, class_weights=None, alpha=None, eps=1e-6):
        """
        Args:
            class_weights: Fixed weights for each class based on dataset statistics
            alpha: Weighting factor for positive/negative balance (single value or per-class)
            eps: Small constant for numerical stability
        """
        super().__init__()
        self.eps = eps
        self.class_weights = class_weights

        # Handle alpha - either single value or class-specific values
        if alpha is None:
            self.alpha = 0.25  # Default value if none provided
            self.class_specific_alpha = False
        elif isinstance(alpha, (float, int)):
            self.alpha = float(alpha)
            self.class_specific_alpha = False
        else:
            # Convert to tensor if list/numpy array
            if isinstance(alpha, (list, tuple, np.ndarray)):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            else:
                self.alpha = alpha
            self.class_specific_alpha = True
        
    def forward(self, slide_prediction, slide_label):
        """
        Calculate weighted cross entropy loss on slide-level predictions.
        
        Args:
            slide_prediction: Model prediction for the whole slide, shape [1, num_classes] or [num_classes]
            slide_label: Ground truth label for the whole slide, shape [1, num_classes] or [num_classes]
            
        Returns:
            total_loss: Scalar loss value
            class_losses: Per-class loss values for monitoring
        """
        # Handle potential batch dimension (though in MIL this is typically 1)
        if len(slide_prediction.shape) > 1 and slide_prediction.shape[0] > 1:
            # If somehow we have a batch of slides, process each slide
            return self._compute_loss(slide_prediction, slide_label)
        
        # Ensure we have the right shapes
        if len(slide_prediction.shape) == 1:
            slide_prediction = slide_prediction.unsqueeze(0)
        if len(slide_label.shape) == 1:
            slide_label = slide_label.unsqueeze(0)
        
        return self._compute_loss(slide_prediction, slide_label)
    
    def _compute_loss(self, prediction, target):
        """Compute the weighted cross entropy loss"""
        # Apply label smoothing
        target = smooth_labels(target, epsilon=0.1) # use label smoothing if required otherwise comment this line

        # Apply sigmoid to get probabilities
        probs = torch.sigmoid(prediction)
        num_classes = prediction.shape[1]
        
        # Ensure alpha has correct format if class-specific
        if self.class_specific_alpha:
            if len(self.alpha) != num_classes:
                raise ValueError(f"Expected alpha to have {num_classes} elements, got {len(self.alpha)}")
            
            # Move alpha to the correct device
            if isinstance(self.alpha, torch.Tensor) and self.alpha.device != prediction.device:
                self.alpha = self.alpha.to(prediction.device)

        # Initialize tensor to hold per-class losses
        class_losses = torch.zeros(num_classes, device=prediction.device)
        
        # Process each class separately with its own alpha weighting
        for c in range(num_classes):
            # Get probabilities and targets for this class
            class_probs = probs[:, c]
            class_targets = target[:, c]

            # Get class-specific alpha if available, otherwise use global alpha
            if self.class_specific_alpha:
                if isinstance(self.alpha, torch.Tensor):
                    class_alpha = self.alpha[c].item()
                else:
                    class_alpha = self.alpha[c]
            else:
                class_alpha = self.alpha

            # Calculate binary cross entropy loss for this class
            # BCE = -[y*log(p) + (1-y)*log(1-p)]
            positive_loss = class_targets * torch.log(class_probs + self.eps)
            negative_loss = (1 - class_targets) * torch.log(1 - class_probs + self.eps)
            bce_loss = -(positive_loss + negative_loss)
            
            # Apply alpha weighting
            # For positive samples (y=1): weight = alpha
            # For negative samples (y=0): weight = (1-alpha)
            alpha_weight = class_targets * class_alpha + (1 - class_targets) * (1 - class_alpha)
            
            # Apply alpha weighting to BCE loss
            weighted_loss = alpha_weight * bce_loss
            
            # Take mean for this class
            class_losses[c] = weighted_loss.mean()
        
        # Apply class weights if provided
        if self.class_weights is not None:
            if isinstance(self.class_weights, (list, tuple, np.ndarray)):
                weights = torch.tensor(self.class_weights, device=class_losses.device, dtype=torch.float32)
            else:
                weights = self.class_weights.to(class_losses.device)
            
            class_losses = class_losses * weights
        
        # Return the summed loss and individual class losses
        return class_losses.sum(), class_losses


def get_params_groups(model1):
    regularized = []
    not_regularized = []
    for name, param in model1.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]


def restart_from_checkpoint(ckp_path, **kwargs):
    """
    Re-start from checkpoint
    """
    if not os.path.isfile(ckp_path):
        return 1
    print("Found checkpoint at {}".format(ckp_path))
    
    # open checkpoint file
    checkpoint = torch.load(ckp_path, map_location="cpu")
    
    # key is what to look for in the checkpoint file
    # value is the object to load
    # example: {'state_dict': model}
    for key, value in kwargs.items():
        if key in checkpoint and value is not None:
            try:
                msg = value.load_state_dict(checkpoint[key], strict=False)
                print("=> loaded '{}' from checkpoint '{}' with msg {}".format(key, ckp_path, msg))
            except TypeError:
                try:
                    msg = value.load_state_dict(checkpoint[key])
                    print("=> loaded '{}' from checkpoint: '{}'".format(key, ckp_path))
                except ValueError:
                    print("=> failed to load '{}' from checkpoint: '{}'".format(key, ckp_path))
        else:
            print("=> key '{}' not found in checkpoint: '{}'".format(key, ckp_path))

    # Return epoch start
    return checkpoint['epoch']


def save_checkpoints(epoch, loss, encoder_loss, metrics, tile_model, slide_model, tile_optimizer, slide_optimizer,
                     scaler, args, *, vq_modules, vq_optimizer, vq_config, vq_columns):
    """Append the epoch to <outdir>/convergence.csv and save checkpoint_{tile,slide,vq}.pth (latest, for resuming),
    plus checkpoint_{tile,slide,vq}_<NNN>.pth every args.save_freq epochs (read by inference_blca.py).

    scaler: the GradScaler of the ViT backward, saved with the ViT. vq_modules: {'msvq': ..., 'decoder': ...}.
    vq_columns: {name: value} appended to the convergence.csv row.
    """
    os.makedirs(args.outdir, exist_ok=True)
    filepath = os.path.join(args.outdir, 'convergence.csv')
    if not os.path.exists(filepath):
        header = ['epoch', 'aggregator_loss', 'encoder_loss', 'macro_auc', 'micro_auc']
        header += [f"{c.replace('_Binary', '')}_auc" for c in args.target_list] + list(vq_columns)
        with open(filepath, 'w') as fconv:
            fconv.write(','.join(header) + '\n')
    row = [epoch, loss, encoder_loss, metrics['macro_auc'], metrics['micro_auc']]
    row += [metrics['per_class'][f'class_{i}']['auc'] for i in range(len(args.target_list))]
    row += list(vq_columns.values())
    with open(filepath, 'a') as fconv:
        fconv.write(','.join(f'{v}' for v in row) + '\n')

    checkpoints = {
        'tile': {'epoch': epoch + 1, 'tile_model': tile_model.state_dict(),
                 'tile_optimizer': tile_optimizer.state_dict(), 'scaler': scaler.state_dict()},
        'slide': {'epoch': epoch + 1, 'slide_model': slide_model.state_dict(),
                  'slide_optimizer': slide_optimizer.state_dict()},
        'vq': {'epoch': epoch + 1, 'msvq': vq_modules['msvq'].state_dict(),
               'decoder': vq_modules['decoder'].state_dict(), 'vq_optimizer': vq_optimizer.state_dict(),
               'config': vq_config},
    }
    for name, obj in checkpoints.items():
        torch.save(obj, os.path.join(args.outdir, f'checkpoint_{name}.pth'))
        if epoch % args.save_freq == 0:
            torch.save(obj, os.path.join(args.outdir, f'checkpoint_{name}_{epoch:03}.pth'))
    print(f"Saved checkpoints for epoch {epoch}")


def calculate_multilabel_metrics(predictions, labels, threshold=None):
    """
    Calculate AUC, FPR, and FNR metrics for multi-label classification.
    
    Args:
        predictions (numpy.ndarray): Array of prediction probabilities with shape [n_samples, n_classes]
        labels (numpy.ndarray): Array of true binary labels with shape [n_samples, n_classes]
        threshold (float or list): Classification threshold(s) (default: None, will calculate optimal per class)
    
    Returns:
        dict: Dictionary containing metrics for each class and macro-averaged metrics
    """
    # Ensure inputs are numpy arrays
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    # Get number of classes
    n_classes = predictions.shape[1]
    
    # If threshold is a single value, use it for all classes
    if threshold is not None and not isinstance(threshold, list):
        thresholds = [threshold] * n_classes
    else:
        thresholds = [None] * n_classes
    # print(f"The thresholds are {thresholds}")
    # Initialize dictionaries to store per-class metrics
    # print(f"AUC-ROC of all classes: {roc_auc_score(labels, predictions, average=None)}")
    class_metrics = {}

    # Variables to store aggregated counts for micro-average calculation
    total_tp = 0
    total_fp = 0
    total_tn = 0
    total_fn = 0
    
    # Calculate metrics for each class
    for c in range(n_classes):
        class_preds = predictions[:, c]
        class_labels = labels[:, c]
        # print(f"Class {c} - Predictions size: {class_preds.size}, Labels: {class_labels.size}")
        # print(f"Class {c} - Predictions: {class_preds}, Labels: {class_labels}")

        # Skip classes with all zeros or all ones in labels (AUC is undefined)
        if np.all(class_labels == 0) or np.all(class_labels == 1):
            class_metrics[f'class_{c}'] = {
                'auc': float('nan'),
                'threshold': 0.5,  # default threshold
                'fpr': 0 if np.all(class_labels == 0) else 1.0,
                'fnr': 1.0 if np.all(class_labels == 0) else 0,
                'true_positives': 0,
                'false_positives': 0,
                'true_negatives': np.sum(class_labels == 0),
                'false_negatives': np.sum(class_labels == 1)
            }

            # Update totals for micro-average
            total_tn += np.sum(class_labels == 0)
            total_fn += np.sum(class_labels == 1)
            continue
        
        # Calculate AUC
        try:
            auc = roc_auc_score(class_labels, class_preds)
            # print(f"AUC-ROC of class {c}: {auc}")
        except ValueError:
            # Handle the case when there's only one class in the labels
            auc = float('nan')
        
        # Compute optimal threshold if not provided
        if thresholds[c] is None:
            fpr, tpr, th_values = roc_curve(class_labels, class_preds)
            # Compute the Youden's J statistic
            youden_j = tpr - fpr
            # Find the optimal threshold
            idx = np.argmax(youden_j)
            threshold_value = th_values[idx]
        else:
            threshold_value = thresholds[c]
        
        # Calculate binary predictions using threshold
        binary_preds = (class_preds >= threshold_value).astype(int)
        
        # Calculate confusion matrix elements
        false_positives = np.sum((binary_preds == 1) & (class_labels == 0))
        true_negatives = np.sum((binary_preds == 0) & (class_labels == 0))
        false_negatives = np.sum((binary_preds == 0) & (class_labels == 1))
        true_positives = np.sum((binary_preds == 1) & (class_labels == 1))

        # Update totals for micro-average
        total_tp += true_positives
        total_fp += false_positives
        total_tn += true_negatives
        total_fn += false_negatives
        
        # Calculate FPR and FNR
        fpr = false_positives / (false_positives + true_negatives) if (false_positives + true_negatives) > 0 else 0
        fnr = false_negatives / (false_negatives + true_positives) if (false_negatives + true_positives) > 0 else 0
        
        # Store metrics for this class
        class_metrics[f'class_{c}'] = {
            'auc': auc,
            'threshold': threshold_value,
            'fpr': fpr,
            'fnr': fnr,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'true_negatives': true_negatives,
            'false_negatives': false_negatives
        }
    
    # Calculate macro-average metrics
    valid_aucs = [metrics['auc'] for metrics in class_metrics.values() if not np.isnan(metrics['auc'])]
    macro_auc = np.mean(valid_aucs) if valid_aucs else float('nan')
    
    macro_fpr = np.mean([metrics['fpr'] for metrics in class_metrics.values()])
    macro_fnr = np.mean([metrics['fnr'] for metrics in class_metrics.values()])

    # Calculate micro-average metrics
    # Micro-averaged FPR and FNR
    micro_fpr = total_fp / (total_fp + total_tn) if (total_fp + total_tn) > 0 else 0
    micro_fnr = total_fn / (total_fn + total_tp) if (total_fn + total_tp) > 0 else 0
    
    # Micro-averaged AUC (using flattened predictions and labels)
    # Filter out classes that have all 0s or all 1s
    valid_indices = []
    for c in range(n_classes):
        class_labels = labels[:, c]
        if not (np.all(class_labels == 0) or np.all(class_labels == 1)):
            valid_indices.append(c)
    
    # Calculate micro-AUC if there are valid classes
    if valid_indices:
        try:
            # Flatten the valid predictions and labels for micro-AUC calculation
            flat_preds = predictions[:, valid_indices].flatten()
            flat_labels = labels[:, valid_indices].flatten()
            micro_auc = roc_auc_score(flat_labels, flat_preds)
        except ValueError:
            micro_auc = float('nan')
    else:
        micro_auc = float('nan')


    # Return combined metrics
    results = {
        'per_class': class_metrics,
        'macro_auc': macro_auc,
        'macro_fpr': macro_fpr,
        'macro_fnr': macro_fnr,
        'micro_auc': micro_auc,
        'micro_fpr': micro_fpr,
        'micro_fnr': micro_fnr,
        'confusion_matrix': {
            'total_true_positives': total_tp,
            'total_false_positives': total_fp,
            'total_true_negatives': total_tn,
            'total_false_negatives': total_fn
        }
    }
    
    return results


# Function to recursively convert NumPy types to native Python types
def convert_to_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj
