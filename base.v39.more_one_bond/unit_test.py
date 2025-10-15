import dag
import random
import rdkit
from rdkit import Chem
import torch
import config
import network
import utils
import numpy as np
import copy
from torch.profiler import profile, record_function, ProfilerActivity
import main


def test_collator():
    '''
    random.seed(58)
    torch.manual_seed(58)
    np.random.seed(58)
    '''

    texts = open('/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/hr_msms_nist.smiles.no_metal.no_special_mol.ms2_only.m+h_m-h_only.ppm10.large_peak_ratio0.1.MSP.train', 'r').read().strip().split('\n\n')

    batch_size = 512
    max_depth = 10
    test_steps = 1

    for test_step in range(test_steps):
        random.shuffle(texts)
        graphs = []
        items = []
        slices = []
        for i in range(len(texts)):
            if len(items) == batch_size:
                break
            d = main.parse_nisp_msp(texts[i])
            mol, meta_long, meta_real = main.decode(d)
            if mol.GetNumAtoms() > 10:
                continue
            inf_dist = config._max_num_nodes
            max_excision_group = random.randint(1, 1)
            graphs.append(dag.Graph(mol))

            item, num_actions = graphs[-1].generate_data(
                meta_long = meta_long,
                meta_real = meta_real,
                precursor_type = d['Precursor_type'],
                max_excision_group = max_excision_group,
            )

            depth = random.randint(0, 5)
            for _ in range(depth):
                if num_actions == 0:
                    break
                graphs[-1] = graphs[-1].perform_action(random.randint(0, num_actions - 1))
                item, num_actions = graphs[-1].generate_data(
                    meta_long = meta_long,
                    meta_real = meta_real,
                    precursor_type = d['Precursor_type'],
                    max_excision_group = max_excision_group,
                )
            items.append(item)
            slices.append(num_actions + 1)

        model = network.Network(
            x_long_dim = config._x_long_dim,
            x_real_dim = config._x_real_dim,
            e_dim = config._e_dim,
            num_encoder_layers = 12,
            embedding_dim = 256,
            ffn_embedding_dim = 256,
            num_attention_heads = 16,
            num_rd_bias_kernel = 256,
            dropout = 0.0,
            attn_dropout = 0.0,
            act_dropout = 0.0,
            num_obk_actions = config._num_obk_actions,
            num_rbk_actions = config._num_rbk_actions,
            num_exn_actions = config._num_exn_actions,
            num_global_neg_hs_actions = config._num_global_neg_hs_actions,
        ).cuda().eval()

        batch_data = utils.collator(items)
        batch_data = utils.move_to_cuda(batch_data)
        '''
        print(f"bs: {len(items)}, max_node: {batch_data['x_long'].size(1)}, max_obk: {batch_data['obk_edge'].size(1)}, max_rbk: {batch_data['rbk_edge'].size(1)}, max_exn: {batch_data['exn_quad'].size(1)}")

        with profile(activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes = True) as prof:
            with record_function("model_inference"):
                model(batch_data).sum().backward()
        print(prof.key_averages(group_by_input_shape = True).table(sort_by = 'self_cuda_time_total', row_limit = 30))
        '''
        with torch.no_grad():
            for _ in range(1000):
                out = model(batch_data)


def test_grad():
    random.seed(58)
    torch.manual_seed(58)
    np.random.seed(58)

    texts = open('/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/hr_msms_nist.smiles.no_metal.no_special_mol.ms2_only.m+h_m-h_only.ppm10.large_peak_ratio0.1.MSP.train', 'r').read().strip().split('\n\n')
    smiles = set()
    for text in texts:
        smiles.add(text.split('\n', maxsplit = 1)[0].split()[1])
    smiles = list(smiles)

    batch_size = 32
    max_depth = 10
    test_steps = 100

    for test_step in range(test_steps):
        random.shuffle(texts)
        graphs = []
        items = []
        slices = []
        for i in range(batch_size):
            d = main.parse_nisp_msp(texts[i])
            mol, meta_long, meta_real = main.decode(d)
            inf_dist = config._max_num_nodes
            max_excision_group = random.randint(1, 1)
            graphs.append(dag.Graph(mol))

            item, num_actions = graphs[i].generate_data(
                meta_long = meta_long,
                meta_real = meta_real,
                precursor_type = d['Precursor_type'],
                inf_dist = inf_dist,
                max_excision_group = max_excision_group,
            )

            depth = random.randint(0, 5)
            for _ in range(depth):
                if num_actions == 0:
                    break
                graphs[i] = graphs[i].perform_action(random.randint(0, num_actions - 1))
                item, num_actions = graphs[i].generate_data(
                    meta_long = meta_long,
                    meta_real = meta_real,
                    precursor_type = d['Precursor_type'],
                    inf_dist = inf_dist,
                    max_excision_group = max_excision_group,
                )
            items.append(item)
            slices.append(num_actions + 1)

        model = network.Network(
            x_long_dim = config._x_long_dim,
            x_real_dim = config._x_real_dim,
            e_dim = config._e_dim,
            num_encoder_layers = 8,
            embedding_dim = 80,
            ffn_embedding_dim = 80,
            num_attention_heads = 16,
            num_rd_bias_kernel = 80,
            dropout = 0.0,
            attn_dropout = 0.0,
            act_dropout = 0.0,
            num_obk_actions = config._num_obk_actions,
            num_rbk_actions = config._num_rbk_actions,
            num_exn_actions = config._num_exn_actions,
            num_global_neg_hs_actions = config._num_global_neg_hs_actions,
        )
        #model.load_state_dict(torch.load('log/ckpt/latest', map_location = 'cpu')['model_state_dict'])

        # model.eval()
        # mx = 0.0
        # '''
        # for i in range(1, len(items)):
        #     items[i] = copy.deepcopy(items[0])
        #     slices[i] = slices[0]
        # '''

        # with torch.no_grad():
        #     batch_data = utils.collator(items)
        #     output = model(batch_data)
        #     action_mask = batch_data['action_mask']
        #     action_mask[:, -1] = True
        #     logits = output[action_mask].split(slices)

        #     for i in range(batch_size):
        #         batch_data = utils.collator(items[i:i + 1])
        #         output = model(batch_data)
        #         action_mask = batch_data['action_mask']
        #         action_mask[:, -1] = True
        #         logit = output[action_mask]
        #         mx = max(mx, (logit - logits[i]).abs().max())
        # print(f"{test_step + 1} done... {mx}")

        model.train()

        batch_data = utils.collator(items)
        output = model(batch_data)
        _output = output.clone().detach()
        action_mask = batch_data['action_mask']
        action_mask[:, -1] = True
        b = torch.randn(action_mask.sum())
        bs = b.split(slices)
        (output[action_mask] * b).sum().backward()
        gs = dict()
        for name, param in model.named_parameters():
            if param.grad is not None:
                gs[name] = param.grad
                param.grad = None

        _outs = []
        for i in range(batch_size):
            batch_data = utils.collator(items[i:i + 1])
            output = model(batch_data)
            _outs.append(output.clone().detach())
            action_mask = batch_data['action_mask']
            action_mask[:, -1] = True
            (output[action_mask] * bs[i]).sum().backward()

        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            g1, g2 = param.grad, gs[name]
            gs[name] = ((g1 - g2).abs() / torch.max(g1.abs(), g2.abs()).clamp(min = 1e-4)).max().item()
        gs = sorted(gs.items(), key = lambda x: x[1])
        print(f"{test_step + 1} done...")
        print(gs)


if __name__ == '__main__':
    '''
    texts = open('/mnt/beegfs/bulk/mirror/df394/data/metabolite-nist-20-ms-ms/hr_msms_nist.smiles.no_metal.no_special_mol.ms2_only.m+h_m-h_only.ppm10.large_peak_ratio0.1.MSP', 'r').read().strip().split('\n\n')
    smiles = set()
    for text in texts:
        smiles.add(text.split('\n', maxsplit = 1)[0].split()[1])
    sz = []
    hs = []
    for smile in smiles:
        mol = Chem.MolFromSmiles(smile)
        s = 0
        for atom in mol.GetAtoms():
            s += atom.GetNumImplicitHs() + atom.GetNumExplicitHs()
        hs.append(s)
        sz.append(mol.GetNumAtoms())
    from IPython import embed; embed()
    '''
        
    test_collator()
    #test_grad()
    #nan_test()
    #test_grad()

