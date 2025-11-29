#!/usr/bin/env python3

import os
import sys
import argparse
import time
import numpy as np
import datetime
import json
import torch
import torch.backends.cudnn as cudnn
from tensorboardX import SummaryWriter
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_distances
from lib.train_util import AverageMeter, save_model
from data.transform import TwoCropTransform, get_transforms
from data.dataset import CustomImageDataset
from loss import ECLoss
from model import ECL

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512'

def args_func():
    parser = argparse.ArgumentParser('argument for enhanced contrastive learner training')
    parser.add_argument('--print_freq', type=int, default=100, help='print frequency')
    parser.add_argument('--batch_size', type=int, default=128, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=12, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=100, help='number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--select_confidence_sample', type=int, default=10, help='epoch of select confidence sample')
    parser.add_argument('--k', type=float, default=None, help='select top k fraction of confidence samples (0-1)')
    parser.add_argument('--temp', type=float, default=0.07, help='temperature for loss function')
    parser.add_argument('--backbone', type=str, default='Xception')
    parser.add_argument('--data_folder', type=str, default=r'E:\PHASE 1\PHASE 1\Unsupervised_DF_Detection-main', help='path to DF dataset')
    parser.add_argument('--image_size', type=int, default=299, help='parameter for RandomResizedCrop')
    parser.add_argument('--pseudo_label_file', type=str,
                        default=r'E:\PHASE 1\PHASE 1\Unsupervised_DF_Detection-main\image_pseudo_labels.json',
                        help='path to pseudo_label.json')

    # ✅ NEW: Save dir in main folder
    parser.add_argument('--save_dir', type=str,
                        default=r'E:\PHASE 1\PHASE 1\Unsupervised_DF_Detection-main',
                        help='directory to save checkpoints')

    args = parser.parse_args()
    return args


def set_loader(pseudo_label_dict, args):
    train_transform = get_transforms(name="train")
    train_dataset = CustomImageDataset(pseudo_label_dict, args.data_folder, TwoCropTransform(train_transform))
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True)

    val_transform = get_transforms(name="val")
    select_confidence_dataset = CustomImageDataset(pseudo_label_dict, args.data_folder, val_transform)
    select_confidence_loader = torch.utils.data.DataLoader(
        select_confidence_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True)

    return train_loader, select_confidence_loader


def set_model(args, device):
    model = ECL()
    criterion = ECLoss(temperature=args.temp)
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            model.backbone = torch.nn.DataParallel(model.backbone)
        model = model.to(device)
        criterion = criterion.to(device)
        cudnn.benchmark = True
    return model, criterion


def train(train_loader, model, criterion, optimizer, epoch, args, device):
    model.train()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    end = time.time()

    for idx, (images, labels, _) in enumerate(train_loader):
        data_time.update(time.time() - end)

        if isinstance(images, (list, tuple)) and len(images) == 2:
            images_concat = torch.cat([images[0], images[1]], dim=0)
        else:
            images_concat = images

        images_concat = images_concat.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        bsz = labels.shape[0]
        _, features = model(images_concat)
        f1, f2 = torch.split(features, [bsz, bsz], dim=0)
        features_for_loss = torch.cat([f1.unsqueeze(1), f2.unsqueeze(1)], dim=1)
        loss = criterion(features_for_loss, labels)

        losses.update(loss.item(), bsz)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_time.update(time.time() - end)
        end = time.time()

        if (idx + 1) % args.print_freq == 0:
            print('Train: [{0}][{1}/{2}]\t'
                  'BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'DT {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'loss {loss.val:.3f} ({loss.avg:.3f})'.format(
                   epoch, idx + 1, len(train_loader), batch_time=batch_time,
                   data_time=data_time, loss=losses))
            sys.stdout.flush()
    return losses.avg


def select_confidence_sample(model, dataloader, args, device):
    model.eval()
    all_features = []
    all_data_names = []

    with torch.no_grad():
        for i, (img, _, image_name) in enumerate(dataloader):
            images = img.to(device, non_blocking=True)
            _, feat_contrast = model(images)
            all_features.append(feat_contrast.cpu().numpy())
            all_data_names.extend(image_name)

    if len(all_features) == 0:
        return {}

    all_features = np.concatenate(all_features, axis=0)
    k_frac = args.k if args.k is not None else 0.1
    k_frac = float(np.clip(k_frac, 0.0, 1.0))

    try:
        kmeans = KMeans(n_clusters=2, init='k-means++', random_state=0)
        kmeans.fit(all_features)
    except Exception as e:
        print("KMeans failed:", e)
        return {}

    cluster_centers = kmeans.cluster_centers_
    labels = kmeans.labels_
    all_distances = cosine_distances(all_features, cluster_centers)

    result_list = []
    for cluster_id in [0, 1]:
        indices_in_cluster = np.where(labels == cluster_id)[0]
        if indices_in_cluster.size == 0:
            continue
        distances = all_distances[indices_in_cluster, cluster_id]
        sorted_idx = indices_in_cluster[np.argsort(distances)]
        K_n = max(1, int(k_frac * len(sorted_idx)))
        top_indices = sorted_idx[:K_n]
        for idx in top_indices:
            result_list.append((all_data_names[idx], int(cluster_id)))

    result_dict = {image_name: str(label) for image_name, label in result_list}
    return result_dict


def main():


    args = args_func()
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if total_mem <= 8:
            args.batch_size = min(args.batch_size, 32)  # safer for 8GB GPU
            args.num_workers = 4
            print(f"Adjusted batch_size={args.batch_size} for {total_mem:.1f} GB GPU")

            
    with open(args.pseudo_label_file, 'r') as file:
        pseudo_label_dict = json.load(file)

    train_loader, select_confidence_loader = set_loader(pseudo_label_dict, args)
    model, criterion = set_model(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    logger = SummaryWriter(log_dir=os.path.join(args.save_dir, "tensorboard"))

    print("Model device:", next(model.parameters()).device)
    print("Running on device:", device)

    for epoch in range(1, args.epochs + 1):
        time1 = time.time()

        if epoch % args.select_confidence_sample == 0 and epoch != args.epochs:
            ckpt_file = os.path.join(args.save_dir, f'ckpt_epoch_{epoch}.pth')
            save_model(model, optimizer, args, epoch, ckpt_file)
            confidence_label_dict = select_confidence_sample(model, select_confidence_loader, args, device)
            if len(confidence_label_dict) > 0:
                train_loader, _ = set_loader(confidence_label_dict, args)

        loss = train(train_loader, model, criterion, optimizer, epoch, args, device)
        time2 = time.time()
        print('epoch {}, total time {:.2f}s'.format(epoch, time2 - time1))

        # save checkpoint every epoch
        ckpt_path = os.path.join(args.save_dir, f"ckpt_epoch_{epoch}.pth")
        torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, ckpt_path)

        # also save as "last.pth"
        last_path = os.path.join(args.save_dir, "last.pth")
        torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }, last_path)

        # TensorBoard logging
        logger.add_scalar('loss', loss, epoch)
        logger.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)

        if torch.cuda.is_available():
            print(f"Epoch {epoch}, CUDA memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        else:
            print(f"Epoch {epoch} completed.")

    logger.close()


if __name__ == '__main__':
    main()
