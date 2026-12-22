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
        parser.add_argument('--model_name', type=str, default='AutoEncoder',
                            help='name of the experiment. It decides where to store samples and models')
        parser.add_argument('--workdir', type=str, default='./results')
        parser.add_argument('--img_size', type=tuple, default=(128, 128, 128)) 
           
        # vae
        parser.add_argument('--num_channels', type=tuple, default=(32, 64, 64))
        parser.add_argument('--latent_channels', type=int, default=8)
        parser.add_argument('--num_res_blocks', type=tuple, default=(2, 2, 2))
        parser.add_argument('--attention_levels', type=tuple, default=(False, False, False))
        parser.add_argument('--norm_num_groups', type=int, default=32)
        parser.add_argument('--with_encoder_nonlocal_attn', type=bool, default=False)
        parser.add_argument('--with_decoder_nonlocal_attn', type=bool, default=False)

        # data
        parser.add_argument('--aug', type=bool, default=True)
        parser.add_argument('--save_path', type=str, default='your_dataset_path')   # <--- EDIT THIS PATH TO YOUR DATASET PATH
        parser.add_argument('--shuffle', type=bool, default=True)
        parser.add_argument('--training_batchsize', type=int, default=4)
        parser.add_argument('--eval_batchsize', type=int, default=2)
        parser.add_argument('--modals_used', type=list, default=['FDG', 'AV45', 'AV1451', 'T1w'])
        parser.add_argument('--first_session', type=str, default='fixed', choices = ['fixed', 'random'])
        parser.add_argument('--longitudinal', type=bool, default=False)
        
        # training
        parser.add_argument('--epochs', type=int, default=300)
        parser.add_argument('--ema_rate', type=float, default=0.999)
        parser.add_argument('--num_updates', type=int, default=1000)
        parser.add_argument('--null_cond_prob', type=float, default=0.25)
        parser.add_argument('--apoe_drop_prob', type=float, default=0.25)
        parser.add_argument('--cdr_drop_prob', type=float, default=0.25)

        parser.add_argument('--is_testing', type=bool, default=False)

        # optimization
        parser.add_argument('--lr', type=float, default=1e-4)
        parser.add_argument('--weight_decay', type=float, default=2e-4)
        
        # loss
        parser.add_argument('--adv_weight', type=float, default=0.001)
        parser.add_argument('--kl_weight', type=float, default=1e-8)
        parser.add_argument('--perceptual_weight', type=float, default=0.5)

        parser.add_argument('--prior_warmup_epochs', type=int, default=20,
                            help='Full epochs of base VAE training before fitting modality references')
        parser.add_argument('--bank_size', type=int, default=32,
                            help='Number of complete posterior mean maps retained per modality')
        parser.add_argument('--dist_weight', type=float, default=0.01,
                            help='Modality distribution loss weight. Zero disables the entire branch')
        parser.add_argument('--anchor_weight', type=float, default=1.0,
                            help='Relative weight of KL(learnable prior || frozen reference)')

        parser.add_argument('--use_adv', type=str, default="True")
        
        parser.add_argument('--save_interval', type=int, default=10)
        parser.add_argument('--eval_interval', type=int, default=1)
        parser.add_argument('--sample_interval', type=int, default=1)

        parser.add_argument('--discriminator_start_epoch', type=int, default=10)
                
        return parser


    def parse(self):
        """Parse our options, create checkpoints directory suffix, and set up gpu device."""
        self.parser = self.initialize(self.parser)
        self.opt = self.parser.parse_args()
        return self.opt
