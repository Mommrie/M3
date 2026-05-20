import os
import wandb
import matplotlib.pyplot as plt


def wandb_init(config, log_dir, resume=False):
    os.environ["WANDB_DIR"] = log_dir
    print(f'wandb is in {os.environ["WANDB_DIR"]}')

    # 如果是恢复项目，需要提供项目的 id
    if resume:
        # 假设 config 中有一个属性 `wandb_id` 用于存储项目的 id
        wandb_id = 'wydbvhvp'
        wandb.init(
            project=config.data_name,
            name=config.exp_name,
            notes="tweak baseline",
            tags=["baseline", "paper1"],
            config=config,
            resume='must',  # 强制恢复项目
            id=wandb_id  # 指定项目的 id
        )
    else:
        wandb.init(
            project=config.data_name,
            name=config.exp_name,
            notes="tweak baseline",
            tags=["baseline", "paper1"],
            config=config,
        )

def draw_picture(indices, loss_arr, val_arr, log_dir):
    # 创建第一个图形（figure）绘制 loss_arr
    plt.figure(1)
    plt.plot(indices, loss_arr, label='loss_arr')  # 绘制loss_arr，添加标签
    plt.legend()
    plt.title('Loss Array')
    save_path_loss = os.path.join(log_dir, 'loss_plot.png')
    plt.savefig(save_path_loss)
    plt.close(1)
    # 创建第二个图形（figure）绘制 val_arr
    plt.figure(2)
    plt.plot(indices, val_arr, label='val_arr')  # 绘制val_arr，添加标签
    plt.legend()
    plt.title('Validation Array')
    save_path_val = os.path.join(log_dir, 'val_plot.png')
    plt.savefig(save_path_val)
    plt.close(2)