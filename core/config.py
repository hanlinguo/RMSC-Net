import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def str2bool(value):
    if value.lower() in ("1", "true"):
        return True
    if value.lower() in ("0", "false"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


parser = argparse.ArgumentParser(description="RMSC-Net")
add_argument_group = parser.add_argument_group


# -----------------------------------------------------------------------------
# Network
net_arg = add_argument_group("Network")
net_arg.add_argument(
    "--use_fundamental", type=str2bool, default=False,
    help="Enable fundamental matrix estimation.")
net_arg.add_argument(
    "--use_ratio", type=int, default=0, choices=[0, 1],
    help="Ratio test mode: 0 off, 1 filter.")
net_arg.add_argument(
    "--use_mutual", type=int, default=0, choices=[0, 1],
    help="Mutual matching mode: 0 off, 1 filter.")
net_arg.add_argument(
    "--ratio_test_th", type=float, default=0.8,
    help="Ratio test threshold.")

# -----------------------------------------------------------------------------
# Data
data_arg = add_argument_group("Data")
data_arg.add_argument(
    "--data_tr", type=str, default=str(ROOT / "data" / "bcl-yfcc-sift-2000-train.hdf5"),
    help="Training dataset path.")
data_arg.add_argument(
    "--data_va", type=str, default=str(ROOT / "data" / "bcl-yfcc-sift-2000-val.hdf5"),
    help="Validation dataset path.")
data_arg.add_argument(
    "--data_te", type=str, default=str(ROOT / "data" / "bcl-yfcc-sift-2000-uktest.hdf5"),
    help="Test dataset path.")
data_arg.add_argument(
    "--workers", type=int, default=0,
    help="Number of data loading workers.")

# -----------------------------------------------------------------------------
# Objective
obj_arg = add_argument_group("Objective")
obj_arg.add_argument(
    "--obj_top_k", type=int, default=-1,
    help="Score rank for RANSAC filtering. Use -1 to disable the rank cutoff.")
obj_arg.add_argument(
    "--obj_geod_th", type=float, default=1e-4,
    help="Geometric error threshold for inlier labels.")

# -----------------------------------------------------------------------------
# Loss
loss_arg = add_argument_group("Loss")
loss_arg.add_argument(
    "--weight_decay", type=float, default=0.0,
    help="Adam weight decay.")
loss_arg.add_argument(
    "--loss_classif", type=float, default=1.0,
    help="Classification loss weight.")
loss_arg.add_argument(
    "--loss_essential", type=float, default=0.5,
    help="Geometry loss weight.")
loss_arg.add_argument(
    "--loss_essential_init_iter", type=int, default=20000,
    help="Number of initial steps with classification loss only.")
loss_arg.add_argument(
    "--geo_loss_margin", type=float, default=0.1,
    help="Upper bound for the geometric error.")

# -----------------------------------------------------------------------------
# Train
train_arg = add_argument_group("Train")
train_arg.add_argument(
    "--run_mode", type=str, default="test", choices=["train", "test"],
    help="Run training or evaluation.")
train_arg.add_argument(
    "--train_lr", type=float, default=1e-3,
    help="Base learning rate.")
train_arg.add_argument(
    "--train_batch_size", type=int, default=32,
    help="Image pairs per training and validation batch.")
train_arg.add_argument(
    "--gpu_id", type=str, default="0",
    help="GPU identifier for CUDA_VISIBLE_DEVICES.")
train_arg.add_argument(
    "--train_iter", type=int, default=500000,
    help="Number of training steps.")
train_arg.add_argument(
    "--log_base", type=str, default=str(ROOT / "runs" / "yfcc"),
    help="Directory for logs and training checkpoints.")
train_arg.add_argument(
    "--val_intv", type=int, default=10000,
    help="Steps between validations.")
train_arg.add_argument(
    "--save_intv", type=int, default=1000,
    help="Steps between checkpoint saves.")

# -----------------------------------------------------------------------------
# Test
test_arg = add_argument_group("Test")
test_arg.add_argument(
    "--test_batch_size", type=int, default=1,
    help="Image pairs per test batch.")
test_arg.add_argument(
    "--use_ransac", type=str2bool, default=False,
    help="Use RANSAC for pose estimation during testing.")
test_arg.add_argument(
    "--model_path", type=str, default=str(ROOT / "weights" / "yfcc"),
    help="Directory containing model_best.pth.")
test_arg.add_argument(
    "--res_path", type=str, default="",
    help="Output directory. Defaults to results/<dataset>/<method>.")

# -----------------------------------------------------------------------------
# Visualization
vis_arg = add_argument_group("Visualization")
vis_arg.add_argument(
    "--tqdm_width", type=int, default=79,
    help="Width of the training progress bar.")


def get_config():
    args = parser.parse_args()
    if min(args.test_batch_size, args.train_batch_size, args.save_intv, args.val_intv) < 1:
        parser.error("Batch sizes and save/validation intervals must be positive")
    if not args.res_path:
        method = "ransac" if args.use_ransac else "native"
        args.res_path = str(ROOT / "results" / Path(args.data_te).stem / method)
    return args
