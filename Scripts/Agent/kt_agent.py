"""
KT Agent
"""
import torch
from torch.distributions import Categorical
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class KtAgent():
    def __init__(self, model_path, device, dim):
        super(KtAgent, self).__init__()
        self.model = torch.load(model_path, map_location=torch.device(device))
        self.dim = dim
        self.device = device

    def test_single_student(self, single_seq_data,h=None,init_len=0):
        device = self.device
        self.model.eval()
        eval_sigmoid = torch.nn.Sigmoid()

        if h is not None:
            h = h.to(device)
        else:
            h = torch.zeros(1, self.dim).to(device)
        prob_list = []
        state_list = []
        pred_label_list = []

        seq_len = len(single_seq_data)
        for seqi in range(init_len-1,seq_len):
            timestep = [x.to(device) for x in single_seq_data[seqi]]
            ques_id = timestep[6]
            related_concept_index = timestep[2]
            filtered_concept_index = timestep[5]
            v = self.model.get_ques_representation_ave(
                ques_id,
                related_concept_index,
                filtered_concept_index,
                1
            )
            ques_h = torch.cat([v, h], dim=1)
            flip_prob_emb = self.model.pi_cog_func(ques_h)
            m = Categorical(flip_prob_emb)
            emb_ap = m.sample()
            emb_p = self.model.cog_matrix[emb_ap, :]
            rt_x = torch.zeros(1, 1, self.dim * 2).to(device)
            h_v, v, logits, rt_x = self.model.obtain_v(timestep, h, rt_x, emb_p)
            prob = eval_sigmoid(logits)
            out_operate_groundtruth =timestep[4]
            out_x_groundtruth = torch.cat([
                h_v.mul(out_operate_groundtruth.repeat(1, h_v.size()[-1]).float()),
                h_v.mul((1 - out_operate_groundtruth).repeat(1, h_v.size()[-1]).float())],
                dim=1)
            out_operate_logits = (prob > 0.5).float()
            out_x_logits = torch.cat([
                h_v.mul(out_operate_logits.repeat(1, h_v.size()[-1]).float()),
                h_v.mul((1 - out_operate_logits).repeat(1, h_v.size()[-1]).float())
            ], dim=1)
            if init_len == 0:
                out_x = torch.cat([out_x_groundtruth, out_x_logits], dim=1)
            else:
                out_x = torch.cat([out_x_logits, out_x_logits], dim=1)
            flip_prob_emb = self.model.pi_sens_func(out_x)
            m = Categorical(flip_prob_emb)
            emb_a = m.sample()
            emb = self.model.acq_matrix[emb_a, :]

            h = self.model.update_state(h, v, emb, out_operate_logits)

            prob_list.append(prob.item())
            state_list.append(h.detach().cpu().clone())
            pred_label_list.append(int(out_operate_logits.item()))
        state_tensor = state_list[-1]
        state_norm = torch.sigmoid(state_tensor)

        return prob_list[-1], state_norm, pred_label_list[-1]

