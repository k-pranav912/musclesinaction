import numpy as np
import pdb
import torch
import musclesinaction.configs.args as args
import inspect
import json
import logging
import musclesinaction.dataloader.data as data
import time
import os
import random
import torch
import musclesinaction.models.modelemgtopose as transmodelemgtopose
import musclesinaction.models.modelposetoemg as transmodelposetoemg
import tqdm


def perspective_projection(points, rotation, translation,
                        focal_length, camera_center):

    batch_size = points.shape[0]
    K = torch.zeros([batch_size, 3, 3], device=points.device)
    K[:,0,0] = focal_length
    K[:,1,1] = focal_length
    K[:,2,2] = 1.
    K[:,:-1, -1] = camera_center

    # Transform points
    #pdb.set_trace()
    points = torch.einsum('bij,bkj->bki', rotation, points)
    points = points + translation.unsqueeze(1)

    # Apply perspective distortion
    projected_points = points / points[:,:,-1].unsqueeze(-1)

    # Apply camera intrinsics
    projected_points = torch.einsum('bij,bkj->bki', K, projected_points)

    return projected_points[:, :, :-1], points

def convert_pare_to_full_img_cam(
        pare_cam, bbox_height, bbox_center,
        img_w, img_h, focal_length, crop_res=224):
    # Converts weak perspective camera estimated by PARE in
    # bbox coords to perspective camera in full image coordinates
    # from https://arxiv.org/pdf/2009.06549.pdf
    s, tx, ty = pare_cam[:, 0], pare_cam[:, 1], pare_cam[:, 2]
    res = 224
    r = bbox_height / res
    tz = 2 * focal_length / (r * res * s)
    #pdb.set_trace()
    cx = 2 * (bbox_center[:, 0] - (img_w / 2.)) / (s * bbox_height)
    cy = 2 * (bbox_center[:, 1] - (img_h / 2.)) / (s * bbox_height)

    cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)

    return cam_t


class NearestNeighbor(object):
    def __init__(self):
        pass

    def train(self, X, y):
        """ X is N x D where each row is an example. Y is 1-dimension of size N """
        # the nearest neighbor classifier simply remembers all the training data
        self.Xtr = X
        self.ytr = y

    def predict(self, X, distance='L2'):
        """ X is N x D where each row is an example we wish to predict label for """
        num_test = X.shape[0]
        # lets make sure that the output type matches the input type
        Ypred = np.zeros((num_test,240), dtype=self.ytr.dtype)

        # loop over all test rows
        for i in range(num_test):
            #print(i,num_test)
            # find the nearest training image to the i'th test image
            # using the L1 distance (sum of absolute value differences)
            if distance == 'L1':
                distances = np.sum(np.abs(self.Xtr - X[i,:]), axis=1)
            # using the L2 distance (sum of absolute value differences)
            if distance == 'L2':
                distances = np.sqrt(np.sum(np.square(self.Xtr - X[i,:]), axis=1))
            min_index = np.argmin(distances) # get the index with smallest distance
            Ypred[i,:] = self.ytr[min_index] # predict the label of the nearest example

        return Ypred

@torch.no_grad()
def main(args, logger):

    logger.info('')
    logger.info('torch version: ' + str(torch.__version__))
    with open(os.path.join(args.log_path, 'args_inference.json'), 'w') as handle:
        json.dump(vars(args), handle, indent=2)
    

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    args.checkpoint_path = args.checkpoint_path + "/" + args.name

    logger.info('Checkpoint path: ' + args.checkpoint_path)
    os.makedirs(args.checkpoint_path, exist_ok=True)

    model_args = {'threed': args.threed,
        'num_tokens': int(args.num_tokens),
    'dim_model': int(args.dim_model),
    'num_classes': int(args.num_classes),
    'num_heads': int(args.num_heads),
    'classif': args.classif,
    'num_encoder_layers':int(args.num_encoder_layers),
    'num_decoder_layers':int(args.num_decoder_layers),
    'dropout_p':float(args.dropout_p),
    'device': args.device,
    'embedding': args.embedding,
    'step': int(args.step)}
    if args.predemg == 'True':
        my_model = transmodelposetoemg.TransformerEnc(**model_args)
    else:
        my_model = transmodelemgtopose.TransformerEnc(**model_args)
    

    if args.resume:
        logger.info('Loading weights from: ' + args.resume)
        load_options = {'map_location': 'cpu'}
        if 'weights_only' in inspect.signature(torch.load).parameters:
            # The project's trusted checkpoint also contains an argparse Namespace.
            load_options['weights_only'] = False
        checkpoint = torch.load(args.resume, **load_options)
        my_model.load_state_dict(checkpoint['my_model'])
        start_epoch = checkpoint['epoch'] + 1
    else:
        start_epoch = 0

    device = torch.device(args.device)
    my_model.to(device)
    my_model.eval()



    logger.info('Initializing data loaders...')
    _, val_loader, _, _, _ = data.create_val_data_loaders(args, logger)

    squared_error = torch.zeros((), device=device, dtype=torch.float64)
    total_values = 0
    for batch in tqdm.tqdm(val_loader):
        skeleton = batch['3dskeleton'].flatten(2).to(device)
        target = batch['emg_values'].to(device)
        predicted = my_model(skeleton, batch['condval'].to(device))
        squared_error += (predicted - target).square().sum()
        total_values += target.numel()

    if not total_values:
        raise ValueError('No validation samples were evaluated')
    logger.info('RMSE: %s', (squared_error / total_values).sqrt().item())


if __name__ == '__main__':

    # DEBUG / WARNING: This is slow, but we can detect NaNs this way:
    # torch.autograd.set_detect_anomaly(True)

    np.set_printoptions(precision=3, suppress=True)
    torch.set_printoptions(precision=3, sci_mode=False)

    # https://github.com/pytorch/pytorch/issues/11201
    torch.multiprocessing.set_sharing_strategy('file_system')
    torch.cuda.empty_cache()

    args = args.inference_args()
    args.bs = 1

    os.makedirs(args.log_path, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[logging.FileHandler(os.path.join(args.log_path, args.name + '.log')),
                  logging.StreamHandler()],
    )
    logger = logging.getLogger(__name__)

    try:

        main(args, logger)

    except Exception as e:

        logger.exception(e)

        logger.warning('Shutting down due to exception...')
        raise


#TEST SKELETON MATRIX FLATTENED OVER TIME
#TEST EMG MATRIX FLATTENED OVER TIME
