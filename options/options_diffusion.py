import argparse

class Option:
    """This class defines options used during both training and CNN_PET_ADCN time. It also implements several helper
    functions such as parsing, printing, and saving the options. It also gathers additional options defined in
    <modify_commandline_options> functions in both dataset class and model class.
    """

    def __init__(self):
        """Reset the class; indicates the class hasn't been initialized"""
        self.parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        self.opt = None

    def initialize(self, parser):
        parser.add_argument('--model_name', type=str, default='LDM',
                            help='name of the experiment. It decides where to store samples and models')
        parser.add_argument('--workdir', type=str, default='./results')
        parser.add_argument('--img_size', type=tuple, default=(128, 128, 128))
        
        # scheduler
        parser.add_argument('--num_train_timesteps', type=int, default=1000)
        parser.add_argument('--num_inference_steps', type=int, default=50)
        parser.add_argument('--schedule', type=str, default='cosine_beta',
                            choices = ['linear_beta', 'cosine_beta', 'scaled_linear_beta', 'sigmoid_beta', 'scaled_sigmoid_beta'])
        parser.add_argument('--set_alpha_to_one', type=bool, default=True)
        parser.add_argument('--steps_offset', type=int, default=0)
        parser.add_argument('--prediction_type', type=str, default='sample', choices = ['epsilon', 'sample', 'v_prediction'])

        parser.add_argument('--clip_sample', type=bool, default=False)
        parser.add_argument('--clip_sample_max', type=float, default=10.0)
        parser.add_argument('--clip_sample_min', type=float, default=-10.0)   
           
        # unet
        parser.add_argument('--num_res_blocks', type=tuple, default=(3, 3, 3, 3))
        parser.add_argument('--num_channels', type=tuple, default=(64, 128, 256, 256))
        parser.add_argument('--attention_levels', type=tuple, default=(False, True, True, True))
        parser.add_argument('--num_head_channels', type=tuple, default=(16, 16, 32, 32))
        parser.add_argument('--norm_num_groups', type=int, default=32)
        parser.add_argument('--gff_scale_age', type=float, default=2.0)
        parser.add_argument('--gff_scale_cdr', type=float, default=2.0)
        parser.add_argument('--use_flash_attention', type=bool, default=True)

        # vae
        parser.add_argument('--num_channels_vae', type=tuple, default=(32, 64, 64))
        parser.add_argument('--latent_channels', type=int, default=8)
        parser.add_argument('--num_res_blocks_vae', type=tuple, default=(2, 2, 2))
        parser.add_argument('--attention_levels_vae', type=tuple, default=(False, False, False))
        parser.add_argument('--norm_num_groups_vae', type=int, default=32)
        parser.add_argument('--with_encoder_nonlocal_attn_vae', type=bool, default=False)
        parser.add_argument('--with_decoder_nonlocal_attn_vae', type=bool, default=False)

        # data
        parser.add_argument('--aug', type=bool, default=True)
        parser.add_argument('--save_path', type=str, default='your_dataset_path')   # <--- EDIT THIS PATH TO YOUR DATASET PATH
        parser.add_argument('--shuffle', type=bool, default=True)
        parser.add_argument('--training_batchsize', type=int, default=2)
        parser.add_argument('--eval_batchsize', type=int, default=4)
        parser.add_argument('--modals_used', type=list, default=['FDG', 'AV45', 'AV1451', 'T1w'])
        parser.add_argument('--first_session', type=str, default='fixed', choices = ['fixed', 'random'])
        
        # training
        parser.add_argument('--epochs', type=int, default=300)
        parser.add_argument('--warmup_epochs', type=int, default=5)
        parser.add_argument('--ema_rate', type=float, default=0.9999)
        parser.add_argument('--num_updates', type=int, default=1000)
        parser.add_argument('--null_cond_prob', type=float, default=0.25)
        parser.add_argument('--apoe_drop_prob', type=float, default=0.25)
        parser.add_argument('--cdr_drop_prob', type=float, default=0.25)
        
        parser.add_argument('--is_testing', type=bool, default=False)

        # optimization
        parser.add_argument('--lr', type=float, default=1e-4)
        parser.add_argument('--weight_decay', type=float, default=1e-6)
        
        # loss
        parser.add_argument('--recon_weight', type=float, default=1.0)
        
        parser.add_argument('--save_interval', type=int, default=10)
        parser.add_argument('--eval_interval', type=int, default=500)
        parser.add_argument('--sample_interval', type=int, default=1)

        parser.add_argument('--latent_scale_factor', type=float, default=2.0) # <--- EDIT THIS SCALE FACTOR TO ADJUST THE SCALE OF THE LATENT SPACE (DEFAULT: 2.0)
        
        # sample
        parser.add_argument('--save_intermediates', type=bool, default=True)        
        parser.add_argument('--guidance_scale', type=float, default=7.5)
        
        parser.add_argument('--test_mode', type=str, default='longitudinal', choices=['longitudinal', 'longitudinal_unknown'])
        parser.add_argument('--longitudinal', type=bool, default=True)
        return parser


    def parse(self):
        """Parse our options, create checkpoints directory suffix, and set up gpu device."""
        self.parser = self.initialize(self.parser)
        self.opt = self.parser.parse_args()
        return self.opt
