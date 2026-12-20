import os
from pathlib import Path
from config import get_config


def main():
    config = get_config()
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    from torch.utils.data import DataLoader
    from data import CorrespondencesDataset, collate_fn, collate_eval_fn
    from RMSCNet import RMSCNet

    model = RMSCNet()
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    def loader(path, batch_size, training=False):
        return DataLoader(CorrespondencesDataset(path, config), batch_size=batch_size,
                          shuffle=training, num_workers=config.workers, pin_memory=True,
                          collate_fn=collate_fn if training else collate_eval_fn)

    if config.run_mode == "train":
        from train import train
        config.log_path = str(Path(config.log_base) / "train")
        Path(config.log_path).mkdir(parents=True, exist_ok=True)
        config.res_path = str(Path(config.log_base) / "valid")
        train(model, loader(config.data_tr, config.train_batch_size, True),
              loader(config.data_va, config.train_batch_size), config)
    else:
        from test import test
        test(loader(config.data_te, config.test_batch_size), model, config)


if __name__ == "__main__":
    main()
