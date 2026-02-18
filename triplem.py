
# FULL TRIPLE MODALITY CSSA FASTER R-CNN (STABLE VERSION)


import os
import numpy as np
import torch
import tqdm
import pandas as pd
from collections import OrderedDict
from PIL import Image
import torchvision
import xml.etree.ElementTree as ET

from torch.utils.data import Dataset, DataLoader
from torchvision.models.resnet import ResNet, Bottleneck
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool
from torchvision.ops import MultiScaleRoIAlign
from torchvision.models.detection.rpn import RegionProposalNetwork, RPNHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.faster_rcnn import TwoMLPHead, FastRCNNPredictor


# PATHS


RGB_ROOT = r"C:\Users\Daruv\Downloads\R-LiViT\R-LiViT\R-LiViT_RGB-T"
LIDAR_ROOT = r"C:\Users\Daruv\Downloads\R-LiViT\R-LiViT\R-LiViT_LiDAR"
MAPPING_CSV = r"C:\Users\Daruv\Downloads\R-LiViT\R-LiViT\rgb_to_lidar_sequence_mapping.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)


# LIDAR → DEPTH


def lidar_to_depth(bin_path, image_size=(720, 1280)):
    if not os.path.exists(bin_path):
        return torch.zeros((1, image_size[0], image_size[1]))

    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    depth = np.zeros(image_size)

    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    x_img = ((x - x.min()) / (x.max() - x.min() + 1e-6) * (image_size[1]-1)).astype(int)
    y_img = ((y - y.min()) / (y.max() - y.min() + 1e-6) * (image_size[0]-1)).astype(int)

    depth[y_img, x_img] = z
    depth = depth / (depth.max() + 1e-6)

    return torch.tensor(depth).unsqueeze(0).float()


# DATASET


class TripleDataset(Dataset):
    def __init__(self):
        self.rgb_root = os.path.join(RGB_ROOT, "rgb")
        self.thermal_root = os.path.join(RGB_ROOT, "thermal")
        self.ann_root = os.path.join(RGB_ROOT, "annotations")
        self.lidar_root = os.path.join(LIDAR_ROOT, "point_clouds")

        self.mapping = pd.read_csv(MAPPING_CSV, dtype=str)

        self.seq_map = {}
        for _, row in self.mapping.iterrows():
            rgb_seq = row["rgbt_seq_id"].zfill(3)
            lidar_seq = row["lidar_seq_id"].zfill(4)
            self.seq_map[rgb_seq] = lidar_seq

        self.samples = []

        for seq in os.listdir(self.rgb_root):
            seq_path = os.path.join(self.rgb_root, seq)
            if not os.path.isdir(seq_path):
                continue

            for img in os.listdir(seq_path):
                if img.endswith(".png"):
                    self.samples.append((seq, img))

        print("Total samples:", len(self.samples))

        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((512, 640)),
            torchvision.transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def parse_xml(self, xml_path):
        tree = ET.parse(xml_path)
        root = tree.getroot()

        boxes, labels = [], []

        for obj in root.findall("object"):
            bbox = obj.find("bndbox")
            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(1)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4))
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        return boxes, labels

    def __getitem__(self, idx):
        seq, img = self.samples[idx]
        base = img.split(".")[0]

        rgb_path = os.path.join(self.rgb_root, seq, img)
        th_path = os.path.join(self.thermal_root, seq, img)
        xml_path = os.path.join(self.ann_root, seq, base + ".xml")

        lidar_seq = self.seq_map.get(seq, None)

        if lidar_seq is None:
            depth = torch.zeros((1, 720, 1280))
        else:
            bin_name = base.zfill(6) + ".bin"
            lidar_bin = os.path.join(self.lidar_root, lidar_seq, bin_name)
            depth = lidar_to_depth(lidar_bin)

        rgb = self.transform(Image.open(rgb_path).convert("RGB"))
        th = self.transform(Image.open(th_path).convert("RGB"))
        depth = torchvision.transforms.Resize((512, 640))(depth)

        boxes, labels = self.parse_xml(xml_path)

        target = {"boxes": boxes, "labels": labels}

        return rgb, th, depth, target


def collate_fn(batch):
    rgb, th, depth, targets = zip(*batch)
    return list(rgb), list(th), list(depth), list(targets)


# ATTENTION BLOCK


class ECABlock(torch.nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.avg_pool = torch.nn.AdaptiveAvgPool2d(1)
        self.conv = torch.nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = torch.nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y


class TripleCSSA(torch.nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.rgb = ECABlock(channel)
        self.th = ECABlock(channel)
        self.lidar = ECABlock(channel)

    def forward(self, r, t, l):
        return (self.rgb(r) + self.th(t) + self.lidar(l)) / 3



# BACKBONE


class ResNetExtractor(ResNet):
    def __init__(self):
        super().__init__(Bottleneck, [3, 4, 6, 3])
        pretrained = torchvision.models.resnet50(weights="DEFAULT")
        self.load_state_dict(pretrained.state_dict())

    def _forward_impl(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x1, x2, x3, x4


class TripleBackbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = ResNetExtractor()
        self.th = ResNetExtractor()
        self.lidar = ResNetExtractor()

        self.fusions = torch.nn.ModuleList([
            TripleCSSA(256),
            TripleCSSA(512),
            TripleCSSA(1024),
            TripleCSSA(2048)
        ])

        self.fpn = FeaturePyramidNetwork(
            [256, 512, 1024, 2048],
            256,
            extra_blocks=LastLevelMaxPool()
        )

    def forward(self, r, t, l):
        rf = self.rgb(r)
        tf = self.th(t)
        lf = self.lidar(l)

        fused = OrderedDict()
        for i in range(4):
            fused[str(i)] = self.fusions[i](rf[i], tf[i], lf[i])

        return self.fpn(fused)



# MODEL


class TripleFasterRCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = TripleBackbone()

        anchor_generator = AnchorGenerator(
            sizes=((32,), (64,), (128,), (256,), (512,)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5
        )

        rpn_head = RPNHead(256,
                           anchor_generator.num_anchors_per_location()[0])

        self.rpn = RegionProposalNetwork(
            anchor_generator,
            rpn_head,
            0.7, 0.3,
            256, 0.5,
            dict(training=2000, testing=1000),
            dict(training=2000, testing=1000),
            0.7
        )

        roi_pool = MultiScaleRoIAlign(
            featmap_names=["0", "1", "2", "3"],
            output_size=7,
            sampling_ratio=2
        )

        box_head = TwoMLPHead(256 * 7 * 7, 1024)
        box_predictor = FastRCNNPredictor(1024, 2)

        self.roi_heads = RoIHeads(
            roi_pool,
            box_head,
            box_predictor,
            0.5, 0.5,
            512, 0.25,
            None,
            0.05,
            0.5,
            100
        )

        self.transform = GeneralizedRCNNTransform(
            min_size=512,
            max_size=640,
            image_mean=[0, 0, 0],
            image_std=[1, 1, 1]
        )

    def forward(self, rgb, th, depth, targets=None):

        rgb, targets = self.transform(rgb, targets)
        th, _ = self.transform(th, targets)
        depth, _ = self.transform(depth, targets)

        features = self.backbone(rgb.tensors,
                                 th.tensors,
                                 depth.tensors)

        proposals, proposal_losses = self.rpn(rgb, features, targets)

        detections, detector_losses = self.roi_heads(
            features, proposals,
            rgb.image_sizes, targets
        )

        losses = {}
        losses.update(proposal_losses)
        losses.update(detector_losses)

        if self.training:
            return losses
        return detections


# INFERENCE FUNCTION


def test_model(model):
    model.eval()

    print("\n--- TEST MODE ---")

    rgb_path = input("Enter RGB image path: ")
    th_path = input("Enter Thermal image path: ")
    lidar_path = input("Enter LiDAR .bin path: ")

    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((512, 640)),
        torchvision.transforms.ToTensor()
    ])

    rgb = transform(Image.open(rgb_path).convert("RGB")).to(DEVICE)
    th = transform(Image.open(th_path).convert("RGB")).to(DEVICE)
    depth = lidar_to_depth(lidar_path)
    depth = torchvision.transforms.Resize((512, 640))(depth).to(DEVICE)

    with torch.no_grad():
        outputs = model([rgb], [th], [depth])

    print("\nDetections:")
    print(outputs)

    print("\nTest Complete.\n")
def train():
    dataset = TripleDataset()
    loader = DataLoader(dataset,
                        batch_size=2,
                        shuffle=True,
                        collate_fn=collate_fn)

    model = TripleFasterRCNN().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    max_epochs = 10

    for epoch in range(max_epochs):

        print(f"\nEpoch {epoch+1}")
        model.train()

        loop = tqdm.tqdm(loader)

        for rgb, th, depth, targets in loop:
            rgb = [i.to(DEVICE) for i in rgb]
            th = [i.to(DEVICE) for i in th]
            depth = [i.to(DEVICE) for i in depth]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            optimizer.zero_grad()
            losses = model(rgb, th, depth, targets)
            loss = sum(losses.values())
            loss.backward()
            optimizer.step()

            loop.set_postfix(loss=loss.item())

        # Save after each epoch
        torch.save(model.state_dict(), "triple_model.pth")

        # Ask user whether to continue
        choice = input("\nContinue training? (y/n): ").lower()

        if choice == "y":
            continue

        else:
            test_choice = input("Do you want to test the model? (y/n): ").lower()

            if test_choice == "y":
                test_model(model)

            print("Stopping training.")
            break

    print("Training Session Finished.")

if __name__ == "__main__":
    train()