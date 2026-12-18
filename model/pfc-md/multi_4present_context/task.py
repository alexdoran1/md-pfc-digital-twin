"""Collections of tasks."""

from __future__ import division
import numpy as np
import math
import sys

import pdb
def get_dist(original_dist):
    '''Get the distance in periodic boundary conditions'''
    return np.minimum(abs(original_dist), 2*np.pi-abs(original_dist))


# generating values of x, y, c_mask specific for tasks
# config contains hyper-parameters used for generating tasks
class Trial(object):
    """Class representing a batch of trials."""

    def __init__(self, config, xtdim, batch_size):
        """A batch of trials.

        Args:
            config: dictionary of configurations
            xtdim: int, number of total time steps
            batch_size: int, batch size
        """
        self.float_type = 'float32'  # This should be the default
        self.config = config
        self.dt = self.config['dt']

        self.n_input = self.config['n_input']
        self.n_output = self.config['n_output']

        self.batch_size = batch_size
        self.xtdim = xtdim

        # time major
        self.x = np.zeros((xtdim, batch_size, self.n_input), dtype=self.float_type)
        self.y = np.zeros((xtdim, batch_size, self.n_output), dtype=self.float_type)

        self.cost_mask = np.zeros((xtdim, batch_size, self.n_output), dtype=self.float_type)
        # strength of input noise
        self._sigma_x = config['sigma_x'] * math.sqrt(2./self.config['alpha'])

    def expand(self, var):
        """Expand an int/float to list."""
        if not hasattr(var, '__iter__'):
            var = [var] * self.batch_size
        return var

    def add(self, loc_type, loc_idx, ons, offs, strengths):
        """Add an input or stimulus output to the indicated channel.

        Args:
            loc_type: str type of information to be added
            loc_idx: index of channel
            ons: int or list, index of onset time
            offs: int or list, index of offset time
            strengths: float, strength of input or target output
            gaussian_center: float. location of gaussian bump, only used if loc_type=='line_gaussian_input' or 'line_gaussian_output'
        """
        self.ons = ons
        self.offs = offs


        if loc_type == 'input':
            for i in range(self.batch_size):
                #print('@@@@@@@@ self.x',self.x[:,0,:])
                self.x[ons[i]: offs[i], i, loc_idx] = strengths[i]

        elif loc_type == 'out':

            for i in range(self.batch_size):
                self.y[ons[i]: offs[i], i, loc_idx] = strengths[i]

        elif loc_type == 'cost_mask':

            for i in range(self.batch_size):
                self.cost_mask[ons[i]: offs[i], i, loc_idx] = strengths[i]

        else:
            raise ValueError('Unknown loc_type')

    def add_x_noise(self):
        #print('add_x_noise')
        self.x[:,:,:] += 2*self.config['rng'].randn(*self.x[:,:,:].shape) * self._sigma_x

        #self.x[:,:,:-2] += 2*self.config['rng'].randn(*self.x[:,:,:-2].shape) * self._sigma_x

    def add_angle_noise_vis(self,on,off,scale,p_coh):
        """Add input noise."""
        #print('add_angle_noise')
        dim = self.config['n_ring_RDM']
        num_noise = int(dim * p_coh)

        noise = self.config['rng'].uniform(-scale, scale, self.x[on:off,:,num_noise:dim].shape)
        self.x[on:off,:,num_noise:dim] = noise


    def add_angle_noise_aud(self,on,off,scale,p_coh):
        """Add input noise."""

        #print('add_angle_noise')
        dim = self.config['n_ring']
        num_noise = int(dim*self.config['p_coh'])
        noise = self.config['rng'].uniform(-scale, scale, self.x[on:off,:,num_noise+dim :2*dim].shape)
        self.x[on:off,:,num_noise+dim:2*dim ] = noise


def _apply_streaming_evidence(trial, config, rng, stim_on, stim_off,
                               vis_mean_0, vis_mean_1, aud_mean_0, aud_mean_1,
                               batch_size):
    """Overwrite static stimulus with per-frame genuinely mixed streaming evidence.

    ALL 4 channels carry BOTH modalities via full-rank rotation matrix.
    Per-frame SNR is low (~0.3), forcing integration over many frames.
    Reversal trials flip evidence sign in first half. Targets unchanged.
    Evidence generation is vectorized; write-back loops over batch.
    """
    snr = config.get('evidence_snr', 0.3)
    reversal_frac = config.get('reversal_fraction', 0.25)
    ch_noise_std = config.get('streaming_channel_noise', 0.3)

    n_frames = int(np.max(stim_off - stim_on))

    # Reversal flags
    is_reversal = rng.random(batch_size) < reversal_frac
    trial.is_reversal = is_reversal

    # Build sign mask: (batch_size, n_frames) — -1 for first half of reversal trials
    sign_mask = np.ones((batch_size, n_frames))
    mid = n_frames // 2
    sign_mask[is_reversal, :mid] = -1.0

    # Direction signals: (batch_size, 1) — true underlying direction per modality
    vis_dir = (vis_mean_0 - vis_mean_1)[:, None]  # (B, 1)
    aud_dir = (aud_mean_0 - aud_mean_1)[:, None]  # (B, 1)

    # Per-frame noisy samples: (batch_size, n_frames)
    vis_samples = snr * sign_mask * vis_dir + rng.normal(0, 1.0, (batch_size, n_frames))
    aud_samples = snr * sign_mask * aud_dir + rng.normal(0, 1.0, (batch_size, n_frames))

    # Full-rank rotation matrix (4 distinct angles, no redundant rows)
    # ch[-6]: 45°, ch[-5]: 135°, ch[-4]: 67.5°, ch[-3]: -22.5°
    ch_noise = rng.normal(0, ch_noise_std, (batch_size, n_frames, 4))
    mixed = np.stack([
         0.707 * vis_samples + 0.707 * aud_samples + ch_noise[:,:,0],
        -0.707 * vis_samples + 0.707 * aud_samples + ch_noise[:,:,1],
         0.383 * vis_samples + 0.924 * aud_samples + ch_noise[:,:,2],
         0.924 * vis_samples - 0.383 * aud_samples + ch_noise[:,:,3],
    ], axis=-1)  # (batch_size, n_frames, 4)

    # Write into trial.x — time-major layout (frames, batch, channels)
    for i in range(batch_size):
        nf = int(stim_off[i] - stim_on[i])
        oi = int(stim_on[i])
        trial.x[oi:oi+nf, i, -6] = mixed[i, :nf, 0]
        trial.x[oi:oi+nf, i, -5] = mixed[i, :nf, 1]
        trial.x[oi:oi+nf, i, -4] = mixed[i, :nf, 2]
        trial.x[oi:oi+nf, i, -3] = mixed[i, :nf, 3]

    if config.get('_streaming_debug', False):
        _on = int(stim_on[0])
        print(f"  [STREAMING] n_frames={n_frames}, snr={snr}, reversals={is_reversal.sum()}/{batch_size}")
        print(f"  [STREAMING] trial.x[{_on}:{_on}+3, 0, -6] = {trial.x[_on:_on+3, 0, -6]}")


def _apply_ambiguous_streaming(trial, config, rng, stim_on, stim_off,
                                proj_signs_list, batch_size):
    """Per-frame streaming for ambiguous conjunction task (K=2 or K=4 projections).

    All K projections share identical 2D evidence (off-axis angles).
    All 4 stimulus channels carry the SAME values (no separable structure).
    """
    snr = config.get('evidence_snr', 0.3)
    reversal_frac = config.get('reversal_fraction', 0.25)
    K = len(proj_signs_list)
    if K == 2:
        interp_sep = config.get('interp_sep', 2 * np.pi / 3)
        thetas = [np.pi / 2 - interp_sep / 2, np.pi / 2 + interp_sep / 2]
    else:
        thetas = [i * np.pi / 4 for i in range(K)]
    n_frames = int(np.max(stim_off - stim_on))

    is_reversal = rng.random(batch_size) < reversal_frac
    trial.is_reversal = is_reversal
    sign_mask = np.ones((batch_size, n_frames))
    sign_mask[is_reversal, :n_frames // 2] = -1.0

    noise_e0 = rng.normal(0, 1.0, (batch_size, n_frames))
    noise_e1 = rng.normal(0, 1.0, (batch_size, n_frames))
    e0 = noise_e0.copy()
    e1 = noise_e1.copy()
    for k in range(K):
        e0 += snr * sign_mask * proj_signs_list[k][:, None] * np.cos(thetas[k])
        e1 += snr * sign_mask * proj_signs_list[k][:, None] * np.sin(thetas[k])

    for i in range(batch_size):
        nf = int(stim_off[i] - stim_on[i])
        oi = int(stim_on[i])
        trial.x[oi:oi+nf, i, -6] = e0[i, :nf]
        trial.x[oi:oi+nf, i, -5] = e1[i, :nf]
        trial.x[oi:oi+nf, i, -4] = e0[i, :nf]  # duplicated — no separable structure
        trial.x[oi:oi+nf, i, -3] = e1[i, :nf]  # duplicated


def _RDM_task(config, mode,**kwargs):
    '''
    Two stimuli are presented simultaneously. The network should indicate which stimulus is stronger.
    '''
    #print('@@@@@@ perform RDM_task')
    dt = config['dt']
    p_cohs = config['p_coh']
    n_input = config['n_input']
    rng = config['rng']
    batch_size = kwargs['batch_size']
    scale_RDM = config['scale_RDM']

    std_scale = config['std_scale']

    # cue stim
    cue_time = int(config['cue_duration'])
    cue_delay_time = int(config['cue_delay'])

    # print('**** cue_delay_time',cue_delay_time)


    cue_on = (rng.uniform(40, 40, batch_size)/dt).astype(int)
    cue_duration = int(cue_time/dt)#60
    cue_off = cue_on + cue_duration
    cue_delay = (rng.uniform(cue_delay_time, cue_delay_time, batch_size)/dt).astype(int)
    # print('cue_delay_time',cue_delay_time)


    #stim epoch
    stim_time = int(config['stim'])
    stim1_on = cue_off+cue_delay
    stim1_during =  (rng.uniform(stim_time, stim_time, batch_size)/dt).astype(int)
    stim1_off = stim1_on + stim1_during
    response_on = stim1_off


    # response end time
    response_duration = int(config['response_time']/dt)
    response_off = response_on + response_duration

    # Late-cue timing override: stimulus BEFORE cue
    if config.get('cue_timing', 'early') in ('late', 'retrocue'):
        stim_time_late_ms = config.get('stim_time_late', 400)
        cue_duration_late = int(config.get('cue_duration_late', 400) / dt)
        # Stimulus starts where early cue ended (frame 42)
        stim1_on = cue_off.copy()
        stim1_during = (rng.uniform(stim_time_late_ms, stim_time_late_ms, batch_size)/dt).astype(int)
        stim1_off = stim1_on + stim1_during
        # Retrocue: add WM delay between stimulus offset and cue onset
        if config.get('cue_timing') == 'retrocue':
            retrocue_delay_ms = config.get('retrocue_delay', 800)
            retrocue_delay_frames = int(retrocue_delay_ms / dt)
            cue_on_late = stim1_off.copy() + retrocue_delay_frames
        else:
            # Late: cue immediately after stimulus
            cue_on_late = stim1_off.copy()
        cue_off_late = cue_on_late + cue_duration_late
        # Response starts after late cue
        response_on = cue_off_late
        response_off = response_on + response_duration
        # Override cue_on/cue_off/cue_duration for downstream channel assignments
        cue_on = cue_on_late
        cue_off = cue_off_late
        cue_duration = cue_duration_late  # keep consistent with HL_task

    xtdim = response_off
    #print('xtdim',xtdim)
    trial = Trial(config, xtdim.max(), batch_size)



    # [FIX 2026-09-09 T02] Declare the cue actually delivered BEFORE the mode branches. Was an
    # implicit `if 'effective_cue' not in dir()` probe of local scope further down: correct today,
    # but a new branch that sets the name conditionally would silently change which cue is sent.
    effective_cue = None
    if mode == 'random':  # Randomly generate parameters
        gamma_bar_vis = rng.uniform(0.9, 1.1,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(-0.9, -1.1,batch_size)#kwargs['gamma_bar']
        c_vis = rng.choice([-0.2,0.2], (batch_size,))
        c_aud = rng.choice([-0.2,0.2], (batch_size,))

        mean_vis_0 = gamma_bar_vis+c_vis
        mean_vis_1 = gamma_bar_vis-c_vis

        mean_aud_0 = gamma_bar_aud+c_aud
        mean_aud_1 = gamma_bar_aud-c_aud

        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=1.0*config['stim_std'], size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=1.0*config['stim_std'], size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=1.0*config['stim_std'], size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=1.0*config['stim_std'], size=batch_size)
        c_cue = rng.choice([-1.0*scale_RDM, 1.0*scale_RDM], (batch_size,))
        # Scale cue by uncertainty (1.0=clear, 0=ambiguous) — must match HL_task behavior
        cue_uncertainty = config.get('cue_uncertainty', 1.0)
        c_cue = c_cue * cue_uncertainty
        p_coh = rng.choice([p_cohs])#


    elif mode == 'random_validate':  # Randomly generate parameters
        gamma_bar_vis = rng.uniform(0.9, 1.1,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(-0.9, -1.1,batch_size)#kwargs['gamma_bar']
        c_vis = rng.choice([-0.2,0.2], (batch_size,))
        c_aud = rng.choice([-0.2,0.2], (batch_size,))

        mean_vis_0 = gamma_bar_vis+c_vis
        mean_vis_1 = gamma_bar_vis-c_vis

        mean_aud_0 = gamma_bar_aud+c_aud
        mean_aud_1 = gamma_bar_aud-c_aud
        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=config['stim_std'], size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=config['stim_std'], size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=config['stim_std'], size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=config['stim_std'], size=batch_size)
        c_cue = rng.choice([-1.0*scale_RDM, 1.0*scale_RDM], (batch_size,))#rng.uniform(-0.06, 0.06, batch_size)
        # Scale cue by uncertainty (1.0=clear, 0=ambiguous) — flows from hp['cue_uncertainty']
        cue_uncertainty = config.get('cue_uncertainty', 1.0)
        c_cue = c_cue * cue_uncertainty
        p_coh = rng.choice([p_cohs])#

    elif mode == 'test1':  # Randomly generate parameters
        # Zhang/Chen validation: Support continuous cue uncertainty (0-1)
        p_coh = kwargs['p_coh']
        c_cue = kwargs['c_cue']
        cue_uncertainty = kwargs.get('cue_uncertainty', 1.0)  # NEW: 0=ambiguous, 1=clear
        stimulus_coherence = kwargs.get('stimulus_coherence', 1.0)  # Sensory SNR (already existed in HL)

        if not hasattr(c_cue, '__iter__'):
            c_cue = np.array([c_cue] * batch_size)

        # Scale cue by uncertainty (NEW for Zhang/Chen validation)
        effective_cue = c_cue * cue_uncertainty  # c_cue in {-1, 1}, scaled to {-u, u}

        gamma_bar_vis = rng.uniform(0.9, 1.1,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(-0.9, -1.1,batch_size)#kwargs['gamma_bar']
        c_vis = rng.choice([-0.2,0.2], (batch_size,))
        c_aud = rng.choice([-0.2,0.2], (batch_size,))

        # Scale stimulus separation by coherence (for 2D psychometric grid)
        mean_vis_0 = gamma_bar_vis + stimulus_coherence * c_vis
        mean_vis_1 = gamma_bar_vis - stimulus_coherence * c_vis

        mean_aud_0 = gamma_bar_aud + stimulus_coherence * c_aud
        mean_aud_1 = gamma_bar_aud - stimulus_coherence * c_aud

        # Use stim_std_test or fallback to stim_std if not available
        stim_scale = config.get('stim_std_test', config.get('stim_std', 0.1))
        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=stim_scale, size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=stim_scale, size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=stim_scale, size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=stim_scale, size=batch_size)


    elif mode == 'test':
        gamma_bar_vis = rng.uniform(1.0, 1.0,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(-1.0, -1.0,batch_size)#kwargs['gamma_bar']

        p_coh = kwargs['p_coh']
        c_cue = kwargs['c_cue']
        c_vis = kwargs['c_vis']
        c_aud = kwargs['c_aud']
        if not hasattr(c_cue, '__iter__'):
            c_cue = np.array([c_cue] * batch_size)
        if not hasattr(c_vis, '__iter__'):
            c_vis = np.array([c_vis] * batch_size)
        if not hasattr(c_aud, '__iter__'):
            c_aud = np.array([c_aud] * batch_size)

        mean_vis_0 = gamma_bar_vis+c_vis
        mean_vis_1 = gamma_bar_vis-c_vis

        mean_aud_0 = gamma_bar_aud+c_aud
        mean_aud_1 = gamma_bar_aud-c_aud
        vis_modality_stim_0 = mean_vis_0#rng.normal(loc=mean_vis_0, scale=config['stim_std_test'], size=batch_size)
        vis_modality_stim_1 = mean_vis_1#rng.normal(loc=mean_vis_1, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_0 = mean_aud_0#rng.normal(loc=mean_aud_0, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_1 = mean_aud_1#rng.normal(loc=mean_aud_1, scale=config['stim_std_test'], size=batch_size)

    elif mode == 'test_for_pca':
        p_coh = kwargs['p_coh']
        c_cue = kwargs['c_cue']
        c_vis = kwargs['c_vis']
        c_aud = kwargs['c_aud']


        gamma_bar_vis = rng.uniform(1.0, 1.0,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(-1.0, -1.0,batch_size)#kwargs['gamma_bar']

        mean_vis_0 = gamma_bar_vis+c_vis
        mean_vis_1 = gamma_bar_vis-c_vis

        mean_aud_0 = gamma_bar_aud+c_aud
        mean_aud_1 = gamma_bar_aud-c_aud


        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=config['stim_std_test'], size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=config['stim_std_test'], size=batch_size)
    elif mode == 'for_SNR':
        p_coh = 0#kwargs['p_coh']
        c_cue = 0#kwargs['c_cue']
        c_vis = 0#kwargs['c_vis']
        c_aud = 0#kwargs['c_aud']


        gamma_bar_vis = rng.uniform(0, 0,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(0, 0,batch_size)#kwargs['gamma_bar']

        mean_vis_0 = gamma_bar_vis+c_vis
        mean_vis_1 = gamma_bar_vis-c_vis

        mean_aud_0 = gamma_bar_aud+c_aud
        mean_aud_1 = gamma_bar_aud-c_aud


        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=0, size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=0, size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=0, size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=0, size=batch_size)


    else:
        raise ValueError('Unknown mode: ' + str(mode))

    batch_0 = rng.uniform(0.00, 0.00, batch_size)#gamma_bar - c
    # vis_modality_stim = rng.choice([0, 1], (batch_size,))
    # aud_modality_stim = rng.choice([0, 1], (batch_size,))

    # Fallback: modes that did not build an explicit effective_cue deliver the raw c_cue, which the
    # 'random' branches have ALREADY scaled by cue_uncertainty (so no double-scaling). [FIX 2026-09-09 T02]
    if effective_cue is None:
        effective_cue = c_cue

    ############################## cue input
    cue_dim = config['n_ring_RDM']
    for i in range(int(cue_dim*p_coh)):
        trial.add('input', i, ons=cue_on, offs=cue_off, strengths=effective_cue)

    ############################## cue input
    context_RDM=1
    context_HL=1
    # Input overlap: mix modalities so each channel carries both vis and aud
    input_overlap = config.get('input_overlap', 0.0)
    if input_overlap > 0:
        alpha = input_overlap
        vis_0_mixed = vis_modality_stim_0 * (1 - alpha) + aud_modality_stim_0 * alpha
        vis_1_mixed = vis_modality_stim_1 * (1 - alpha) + aud_modality_stim_1 * alpha
        aud_0_mixed = aud_modality_stim_0 * (1 - alpha) + vis_modality_stim_0 * alpha
        aud_1_mixed = aud_modality_stim_1 * (1 - alpha) + vis_modality_stim_1 * alpha
        vis_modality_stim_0, vis_modality_stim_1 = vis_0_mixed, vis_1_mixed
        aud_modality_stim_0, aud_modality_stim_1 = aud_0_mixed, aud_1_mixed

    # Conjunction angle: non-orthogonal encoding mixes dim1/dim2 onto shared channels
    # At 90° (default): orthogonal, no mixing. At <90°: condition number = 1/sin(angle)
    conjunction_angle = config.get('conjunction_angle', 90.0)
    if conjunction_angle < 89.9:
        theta_rad = np.radians(conjunction_angle)
        cos_t, sin_t = np.cos(theta_rad), np.sin(theta_rad)
        # dim1 = (vis_0, vis_1), dim2 = (aud_0, aud_1) in orthogonal base
        # Rotated dim2 = cos(θ)*dim1 + sin(θ)*dim2_ortho
        ch0 = vis_modality_stim_0 + cos_t * aud_modality_stim_0  # was: vis_0 + 0*aud_0
        ch1 = vis_modality_stim_1 + cos_t * aud_modality_stim_1
        ch2 = sin_t * aud_modality_stim_0  # was: 0*vis_0 + aud_0
        ch3 = sin_t * aud_modality_stim_1
        vis_modality_stim_0, vis_modality_stim_1 = ch0, ch1
        aud_modality_stim_0, aud_modality_stim_1 = ch2, ch3

    trial.add('input', -6, ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_0)
    trial.add('input', -5, ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_1)
    trial.add('input', -4, ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_0)
    trial.add('input', -3, ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_1)

    # Streaming evidence: overwrite static stimulus with per-frame genuinely mixed evidence
    if config.get('streaming_evidence', False):
        _apply_streaming_evidence(
            trial, config, rng, stim1_on, stim1_off,
            vis_modality_stim_0, vis_modality_stim_1,
            aud_modality_stim_0, aud_modality_stim_1,
            batch_size)

    trial.add('input', -2, ons=cue_on, offs=response_off, strengths=trial.expand(1))
    if mode == 'for_SNR':
        trial.add('input', -2, ons=cue_on, offs=response_off, strengths=trial.expand(0))



    output_target0 = 1. * (c_cue*context_RDM > batch_0)*(mean_vis_0 > mean_vis_1)
    output_target1 = 1. * (c_cue*context_RDM > batch_0)*(mean_vis_0 <= mean_vis_1)
    output_target2 = 1. * (c_cue*context_RDM <= batch_0)*(np.abs(mean_aud_0) > np.abs(mean_aud_1))
    output_target3 = 1. * (c_cue*context_RDM <= batch_0)*(np.abs(mean_aud_0) <= np.abs(mean_aud_1))

    # [XOR-CONTINGENCY 2026-07-17, default OFF, byte-identical when off] Context-conditional SIGN FLIP
    # on SHARED response channels. The SAME stimulus feature maps to OPPOSITE responses across context,
    # so a purely additive readout DV = a(context) + g(stimulus) CANNOT solve it: the sign of
    # d(DV)/d(stimulus) would have to flip with context, which a sum cannot do (Minsky-Papert; the
    # interaction has S_cs > 0 / mixed partial != 0). This makes a genuine PRODUCT load-bearing (why-mult),
    # unlike the disjoint-channel 4AFC above which context SELECTS (separable, S_cs = 0). NOTE: XOR forces
    # a product (why-mult/why-interaction), it does NOT by itself force spike timing (a rate-mult model
    # solves it); pair with a variance/burst mechanism for why-spiking. Discriminate coupling by the
    # coupling-locus mixed partial, NOT the readout S_cs (an additive-coupled net still solves XOR via
    # recurrence with a rank-2 readout). See LIVE_FACTS 2026-07-17 registry.
    if config.get('xor_contingency', False):
        _ctx = (c_cue * context_RDM > batch_0)          # context boolean (same expression as above)
        _stim = (mean_vis_0 > mean_vis_1)               # single stimulus feature
        _xor = (_stim != _ctx)                          # context-conditional flip: True -> channel 1
        output_target0 = 1. * (~_xor)                   # SHARED channel 0 (both contexts use it)
        output_target1 = 1. * (_xor)                    # SHARED channel 1
        output_target2 = 0. * output_target2            # unused (preserve shape/dtype)
        output_target3 = 0. * output_target3
    # print('c_cue',c_cue)
    # #print('mean',mean_vis_0,mean_vis_1,mean_aud_0,mean_aud_0)
    # print('**',vis_modality_stim_0,vis_modality_stim_1,aud_modality_stim_0,aud_modality_stim_1)
    # print('@@',output_target0,output_target1,output_target2,output_target3)




    ########## output
    trial.add('out', 0, ons=response_on, offs=response_off, strengths=output_target0)
    trial.add('out', 1, ons=response_on, offs=response_off, strengths=output_target1)
    trial.add('out', 2, ons=response_on, offs=response_off, strengths=output_target2)
    trial.add('out', 3, ons=response_on, offs=response_off, strengths=output_target3)
    #trial.add('out', 4, ons=response_on, offs=response_off, strengths=trial.expand(0.1*context_RDM))


    ############################## mask

    if config['mask_start']=='cueOn':
        trial.add('cost_mask', 0, ons=cue_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 1, ons=cue_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 2, ons=cue_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 3, ons=cue_on, offs=response_off, strengths=trial.expand(1.))
    elif config['mask_start']=='delayOn':
        trial.add('cost_mask', 0, ons=cue_off, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 1, ons=cue_off, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 2, ons=cue_off, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 3, ons=cue_off, offs=response_off, strengths=trial.expand(1.))
    elif config['mask_start']=='stimOn':
        trial.add('cost_mask', 0, ons=stim1_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 1, ons=stim1_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 2, ons=stim1_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 3, ons=stim1_on, offs=response_off, strengths=trial.expand(1.))
    elif config['mask_start']=='respOn':
        trial.add('cost_mask', 0, ons=response_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 1, ons=response_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 2, ons=response_on, offs=response_off, strengths=trial.expand(1.))
        trial.add('cost_mask', 3, ons=response_on, offs=response_off, strengths=trial.expand(1.))

    target_choice =   1*(c_cue*context_RDM> batch_0)*(mean_vis_0 > mean_vis_1) \
                      +2*(c_cue*context_RDM> batch_0)*(mean_vis_0 <= mean_vis_1) \
                      +3*(c_cue*context_RDM<=batch_0)*(np.abs(mean_aud_0) > np.abs(mean_aud_1)) \
                      +4*(c_cue*context_RDM<=batch_0)*(np.abs(mean_aud_0) <= np.abs(mean_aud_1))

    # Wrong-context target: what the answer would be if network attended wrong modality
    wrong_ctx_target_vis = 1*(mean_vis_0 > mean_vis_1) + 2*(mean_vis_0 <= mean_vis_1)
    wrong_ctx_target_aud = 3*(np.abs(mean_aud_0) > np.abs(mean_aud_1)) + 4*(np.abs(mean_aud_0) <= np.abs(mean_aud_1))
    wrong_ctx_choice = np.where(
        target_choice <= 2,  # correct is visual → wrong would be auditory
        wrong_ctx_target_aud,
        wrong_ctx_target_vis  # correct is auditory → wrong would be visual
    )

    if config.get('cue_timing', 'early') == 'retrocue':
        trial.epochs = {
            'fix': (None, stim1_on),
            'stimulus': (stim1_on, stim1_off),
            'wm_delay': (stim1_off, cue_on),  # WM maintenance period (no input)
            'cue_stimulus': (cue_on, cue_off),  # kept for generate_trials() compat
            'late_cue': (cue_on, cue_off),
            'response': (response_on, response_off)
        }
    elif config.get('cue_timing', 'early') == 'late':
        trial.epochs = {
            'fix': (None, stim1_on),
            'stimulus': (stim1_on, stim1_off),
            'cue_stimulus': (cue_on, cue_off),  # kept for generate_trials() compat
            'late_cue': (cue_on, cue_off),
            'response': (response_on, response_off)
        }
    else:
        trial.epochs = {'fix': (None, stim1_on),
                        'cue_stimulus':(cue_on, cue_off),
                        'stimulus': (stim1_on, stim1_off),
                        'response': (response_on, response_off)}

    trial.cue_timing = config.get('cue_timing', 'early')
    trial.strength_cue = c_cue
    trial.strength_0    = batch_0
    trial.context_RDM = context_RDM
    trial.context_HL = context_HL

    trial.mean_vis_0 = mean_vis_0
    trial.mean_vis_1 = mean_vis_1
    trial.mean_aud_0 = mean_aud_0
    trial.mean_aud_1 = mean_aud_1

    trial.gamma_bar_vis = gamma_bar_vis
    trial.gamma_bar_aud = gamma_bar_aud
    trial.c_vis = c_vis
    trial.c_aud = c_aud


    trial.batch_0 = batch_0
    trial.p_coh = p_coh

    trial.output_target0 = output_target0
    trial.output_target1 = output_target1
    trial.output_target2 = output_target2
    trial.output_target3 = output_target3

    trial.target_choice = target_choice
    trial.wrong_ctx_choice = wrong_ctx_choice

    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    return trial


def _HL_task(config, mode,**kwargs):
    '''
    Two stimuli are presented simultaneously. The network should indicate which stimulus is stronger.
    '''
    #print('************ perform HL_task')
    dt = config['dt']
    p_cohs = config['p_coh']
    n_input = config['n_input']

    rng = config['rng']
    response_duration = int(200/dt)
    batch_size = kwargs['batch_size']
    scale_HL = config['scale_HL']



    # cue stim
    cue_time = int(config['cue_duration'])
    cue_delay_time = int(config['cue_delay'])
    cue_on = (rng.uniform(40, 40, batch_size)/dt).astype(int)
    cue_duration = int(cue_time/dt)#60
    cue_off = cue_on + cue_duration
    cue_delay = (rng.uniform(cue_delay_time, cue_delay_time, batch_size)/dt).astype(int)

    #stim epoch
    stim_time = int(config['stim'])
    stim1_on = cue_off+cue_delay
    stim1_during =  (rng.uniform(stim_time, stim_time, batch_size)/dt).astype(int)
    stim1_off = stim1_on + stim1_during
    response_on = stim1_off

    # response end time
    response_duration = int(config['response_time']/dt)
    response_off = response_on + response_duration

    # Late-cue timing override: stimulus BEFORE cue
    if config.get('cue_timing', 'early') in ('late', 'retrocue'):
        stim_time_late_ms = config.get('stim_time_late', 400)
        cue_duration_late = int(config.get('cue_duration_late', 400) / dt)
        # Stimulus starts where early cue ended (frame 42)
        stim1_on = cue_off.copy()
        stim1_during = (rng.uniform(stim_time_late_ms, stim_time_late_ms, batch_size)/dt).astype(int)
        stim1_off = stim1_on + stim1_during
        # Retrocue: add WM delay between stimulus offset and cue onset
        if config.get('cue_timing') == 'retrocue':
            retrocue_delay_ms = config.get('retrocue_delay', 800)
            retrocue_delay_frames = int(retrocue_delay_ms / dt)
            cue_on_late = stim1_off.copy() + retrocue_delay_frames
        else:
            # Late: cue immediately after stimulus
            cue_on_late = stim1_off.copy()
        cue_off_late = cue_on_late + cue_duration_late
        # Response starts after late cue
        response_on = cue_off_late
        response_off = response_on + response_duration
        # Override cue_on/cue_off/cue_duration for downstream channel assignments
        cue_on = cue_on_late
        cue_off = cue_off_late
        cue_duration = cue_duration_late  # HL sequences must match late cue window

    xtdim = response_off
    #print('xtdim',xtdim)
    trial = Trial(config, xtdim.max(), batch_size)


    gamma_bar_vis = rng.uniform(0.9, 1.1,batch_size)#kwargs['gamma_bar']
    gamma_bar_aud = rng.uniform(-0.9, -1.1,batch_size)#kwargs['gamma_bar']
    c_vis = rng.choice([-0.2,0.2], (batch_size,))
    c_aud = rng.choice([-0.2,0.2], (batch_size,))


    mean_vis_0 = gamma_bar_vis+c_vis
    mean_vis_1 = gamma_bar_vis-c_vis
    mean_aud_0 = gamma_bar_aud+c_aud
    mean_aud_1 = gamma_bar_aud-c_aud


    # [FIX 2026-09-09 T02] Declare the cue actually delivered BEFORE the mode branches. Was an
    # implicit `if 'effective_cue' not in dir()` probe of local scope further down: correct today,
    # but a new branch that sets the name conditionally would silently change which cue is sent.
    effective_cue = None
    if mode == 'random':  # Randomly generate parameters
        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=1.0*config['stim_std'], size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=1.0*config['stim_std'], size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=1.0*config['stim_std'], size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=1.0*config['stim_std'], size=batch_size)
        c_cue = rng.choice([-1.0*scale_HL, 1.0*scale_HL], (batch_size,))
        # Scale cue by uncertainty (1.0=clear, 0=ambiguous) — flows from hp['cue_uncertainty']
        cue_uncertainty = config.get('cue_uncertainty', 1.0)
        c_cue = c_cue * cue_uncertainty
        p_coh = rng.choice([p_cohs])#


    elif mode == 'random_validate':  # Randomly generate parameters
        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=config['stim_std'], size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=config['stim_std'], size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=config['stim_std'], size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=config['stim_std'], size=batch_size)

        c_cue = rng.choice([-1.0*scale_HL, 1.0*scale_HL], (batch_size,))
        p_coh = rng.choice([p_cohs])#


    elif mode == 'test1':  # Randomly generate parameters
        # Zhang/Chen validation: Support continuous cue uncertainty (0-1)
        p_coh = kwargs['p_coh']
        c_cue = kwargs['c_cue']
        cue_uncertainty = kwargs.get('cue_uncertainty', 1.0)  # NEW: 0=ambiguous, 1=clear
        stimulus_coherence = kwargs.get('stimulus_coherence', 1.0)  # Sensory SNR

        if not hasattr(c_cue, '__iter__'):
            c_cue = np.array([c_cue] * batch_size)

        # Scale cue by uncertainty (NEW for Zhang/Chen validation)
        effective_cue = c_cue * cue_uncertainty  # c_cue in {-1, 1}, scaled to {-u, u}

        gamma_bar_vis = rng.uniform(0.9, 1.1,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(-0.9, -1.1,batch_size)#kwargs['gamma_bar']
        c_vis = rng.choice([-0.2,0.2], (batch_size,))
        c_aud = rng.choice([-0.2,0.2], (batch_size,))

        # Scale stimulus separation by coherence (for 2D psychometric grid)
        mean_vis_0 = gamma_bar_vis + stimulus_coherence * c_vis
        mean_vis_1 = gamma_bar_vis - stimulus_coherence * c_vis

        mean_aud_0 = gamma_bar_aud + stimulus_coherence * c_aud
        mean_aud_1 = gamma_bar_aud - stimulus_coherence * c_aud

        # Use stim_std (HL task doesn't have stim_std_test, use fallback)
        stim_scale = config.get('stim_std_test', config['stim_std'])
        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=stim_scale, size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=stim_scale, size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=stim_scale, size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=stim_scale, size=batch_size)



    elif mode == 'test':
        p_coh = kwargs['p_coh']
        c_cue = kwargs['c_cue']
        c_vis = kwargs['c_vis']
        c_aud = kwargs['c_aud']
        if not hasattr(c_cue, '__iter__'):
            c_cue = np.array([c_cue] * batch_size)
        if not hasattr(c_vis, '__iter__'):
            c_vis = np.array([c_vis] * batch_size)
        if not hasattr(c_aud, '__iter__'):
            c_aud = np.array([c_aud] * batch_size)

        mean_vis_0 = gamma_bar_vis+c_vis
        mean_vis_1 = gamma_bar_vis-c_vis

        mean_aud_0 = gamma_bar_aud+c_aud
        mean_aud_1 = gamma_bar_aud-c_aud
        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=config['stim_std_test'], size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=config['stim_std_test'], size=batch_size)


    elif mode == 'test_for_pca':
        p_coh = kwargs['p_coh']
        c_cue = kwargs['c_cue']
        c_vis = kwargs['c_vis']
        c_aud = kwargs['c_aud']
        if not hasattr(c_cue, '__iter__'):
            c_cue = np.array([c_cue] * batch_size)
        if not hasattr(c_vis, '__iter__'):
            c_vis = np.array([c_vis] * batch_size)
        if not hasattr(c_aud, '__iter__'):
            c_aud = np.array([c_aud] * batch_size)

        # gamma_bar_vis = rng.uniform(0.9, 1.1,batch_size)#kwargs['gamma_bar']
        # gamma_bar_aud = rng.uniform(-0.9, -1.1,batch_size)#kwargs['gamma_bar']
        gamma_bar_vis = rng.uniform(1.0, 1.0,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(-1.0, -1.0,batch_size)#kwargs['gamma_bar']


        mean_vis_0 = gamma_bar_vis+c_vis
        mean_vis_1 = gamma_bar_vis-c_vis

        mean_aud_0 = gamma_bar_aud+c_aud
        mean_aud_1 = gamma_bar_aud-c_aud


        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=config['stim_std_test'], size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=config['stim_std_test'], size=batch_size)
    elif mode == 'for_SNR':
        p_coh = 0#kwargs['p_coh']
        c_cue = 0#kwargs['c_cue']
        c_vis = 0#kwargs['c_vis']
        c_aud = 0#kwargs['c_aud']
        if not hasattr(c_cue, '__iter__'):
            c_cue = np.array([c_cue] * batch_size)
        if not hasattr(c_vis, '__iter__'):
            c_vis = np.array([c_vis] * batch_size)
        if not hasattr(c_aud, '__iter__'):
            c_aud = np.array([c_aud] * batch_size)

        # gamma_bar_vis = rng.uniform(0.9, 1.1,batch_size)#kwargs['gamma_bar']
        # gamma_bar_aud = rng.uniform(-0.9, -1.1,batch_size)#kwargs['gamma_bar']
        gamma_bar_vis = rng.uniform(0, 0,batch_size)#kwargs['gamma_bar']
        gamma_bar_aud = rng.uniform(0, 0,batch_size)#kwargs['gamma_bar']


        mean_vis_0 = gamma_bar_vis+c_vis
        mean_vis_1 = gamma_bar_vis-c_vis

        mean_aud_0 = gamma_bar_aud+c_aud
        mean_aud_1 = gamma_bar_aud-c_aud


        vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=config['stim_std_test'], size=batch_size)
        vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=config['stim_std_test'], size=batch_size)
        aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=config['stim_std_test'], size=batch_size)

    else:
        raise ValueError('Unknown mode: ' + str(mode))

    batch_0 = rng.uniform(0.00, 0.00, batch_size)#gamma_bar - c


    # vis_modality_stim = rng.choice([0, 1], (batch_size,))
    # aud_modality_stim = rng.choice([0, 1], (batch_size,))

    # Fallback: modes that did not build an explicit effective_cue deliver the raw c_cue, which the
    # 'random' branches have ALREADY scaled by cue_uncertainty (so no double-scaling). [FIX 2026-09-09 T02]
    if effective_cue is None:
        effective_cue = c_cue

    cue_dim = config['n_ring_HL']
    dim_start = config['n_ring_RDM']
    # cue input
    ############################## cue input
    num_zero=int(cue_duration*config['sparsity_HL'])
    num_nonzero= cue_duration-num_zero

    HL_sequences=[]
    for i in range(batch_size):
        HL_sequence_zero = 0.0*np.ones(num_zero)
        # Use effective_cue (scaled by cue_uncertainty in test1 mode)
        HL_sequence_h = effective_cue[i]*np.ones(int(p_coh*num_nonzero))
        #print('HL_sequence_h',cue_duration,HL_sequence_h)
        HL_sequence_l = -effective_cue[i]*np.ones(num_nonzero-int(p_coh*num_nonzero))
        #print('HL_sequence_l',HL_sequence_l)
        HL_sequence = np.concatenate((HL_sequence_h,HL_sequence_l,HL_sequence_zero),axis=0)
        np.random.shuffle(HL_sequence)
        HL_sequences.append(HL_sequence)
    HL_sequences = np.array(HL_sequences)
    #print('HL_sequences',HL_sequences)

    ############################## cue input
    context_RDM=1
    context_HL=1
    if config.get('ambiguous_stim', False):
        # No modality selection cue — set both cue channels to constant "attend-both"
        for i in range(dim_start, dim_start + cue_dim):
            trial.add('input', i, ons=cue_on, offs=cue_off, strengths=trial.expand(1.0))
    else:
        for i in range(dim_start, dim_start + cue_dim):
            trial.add('input', i, ons=cue_on, offs=cue_off, strengths=HL_sequences)

    # Input overlap: mix modalities so each channel carries both vis and aud
    input_overlap = config.get('input_overlap', 0.0)
    if input_overlap > 0:
        alpha = input_overlap
        vis_0_mixed = vis_modality_stim_0 * (1 - alpha) + aud_modality_stim_0 * alpha
        vis_1_mixed = vis_modality_stim_1 * (1 - alpha) + aud_modality_stim_1 * alpha
        aud_0_mixed = aud_modality_stim_0 * (1 - alpha) + vis_modality_stim_0 * alpha
        aud_1_mixed = aud_modality_stim_1 * (1 - alpha) + vis_modality_stim_1 * alpha
        vis_modality_stim_0, vis_modality_stim_1 = vis_0_mixed, vis_1_mixed
        aud_modality_stim_0, aud_modality_stim_1 = aud_0_mixed, aud_1_mixed

    # --- AMBIGUOUS CONJUNCTION TASK ---
    if config.get('ambiguous_stim', False):
        K = config.get('n_projections', 2)
        n_classes = 2 ** K
        evidence_strength = config.get('ambig_evidence_strength', 0.4)

        # Compute projection angles
        if K == 2:
            interp_sep = config.get('interp_sep', 2 * np.pi / 3)
            thetas = [np.pi / 2 - interp_sep / 2, np.pi / 2 + interp_sep / 2]
        else:
            # K=4: semicircle spacing (0, 45, 90, 135 deg) — all independent, no anti-parallel pairs
            thetas = [i * np.pi / 4 for i in range(K)]

        # Generate K independent projection signs
        proj_signs = [rng.choice([-1.0, 1.0], batch_size) for _ in range(K)]

        # Generate shared 2D evidence with directional bias from all K projections
        e0 = rng.normal(0, 1.0, batch_size)
        e1 = rng.normal(0, 1.0, batch_size)
        for k in range(K):
            e0 += evidence_strength * proj_signs[k] * np.cos(thetas[k])
            e1 += evidence_strength * proj_signs[k] * np.sin(thetas[k])

        # Duplicate to ALL 4 stimulus channels (no separable structure)
        vis_modality_stim_0 = e0
        vis_modality_stim_1 = e1
        aud_modality_stim_0 = e0  # identical!
        aud_modality_stim_1 = e1  # identical!

        # Compute actual projected directions and binary labels
        proj_values = []
        proj_binary = []
        for k in range(K):
            pv = e0 * np.cos(thetas[k]) + e1 * np.sin(thetas[k])
            proj_values.append(pv)
            proj_binary.append((pv <= 0).astype(int))

        # Conjunction label = sum(proj_binary[k] * 2^k)
        label_array = np.zeros(batch_size, dtype=int)
        for k in range(K):
            label_array += proj_binary[k] * (2 ** k)

        # Generate output targets (one-hot over n_classes)
        output_targets = {}
        for c in range(n_classes):
            output_targets[c] = (label_array == c).astype(float)

        # Backward compat: set vis_binary/aud_binary for K=2 downstream code
        if K == 2:
            vis_binary = proj_binary[1].astype(float)  # bit1 = vis
            aud_binary = proj_binary[0].astype(float)  # bit0 = aud
            vis_proj = proj_values[1]
            aud_proj = proj_values[0]

        # Override mean_vis/aud for downstream target_choice (only used for non-ambiguous path)
        mean_vis_0 = np.where(proj_values[0] > 0, 1.2, 0.8)
        mean_vis_1 = np.where(proj_values[0] > 0, 0.8, 1.2)
        mean_aud_0 = np.where(proj_values[-1] > 0, -0.8, -1.2)
        mean_aud_1 = np.where(proj_values[-1] > 0, -1.2, -0.8)

        # Force cue to constant (attend-both) for target routing
        c_cue = np.ones(batch_size)

        # Conflict diagnostic: not all projections have the same sign
        all_same_sign = np.ones(batch_size, dtype=bool)
        for k in range(1, K):
            all_same_sign &= (np.sign(proj_values[k]) == np.sign(proj_values[0]))
        is_conflicting = ~all_same_sign
        conflict_frac = is_conflicting.mean()
        if not getattr(_HL_task, '_ambig_printed', False):
            angle_str = "/".join([f"{np.degrees(t):.0f}" for t in thetas])
            print(f"  [CONJUNCTION] K={K}, angles={angle_str}deg, "
                  f"n_classes={n_classes}, conflict={conflict_frac:.2f}")
            _HL_task._ambig_printed = True

        # Store proj_signs for streaming evidence
        trial._proj_signs = proj_signs
        trial._thetas = thetas

    trial.add('input', -6, ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_0)
    trial.add('input', -5, ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_1)
    trial.add('input', -4, ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_0)
    trial.add('input', -3, ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_1)

    # Streaming evidence: overwrite static stimulus with per-frame genuinely mixed evidence
    if config.get('streaming_evidence', False):
        if config.get('ambiguous_stim', False):
            _apply_ambiguous_streaming(
                trial, config, rng, stim1_on, stim1_off,
                trial._proj_signs, batch_size)
        else:
            _apply_streaming_evidence(
                trial, config, rng, stim1_on, stim1_off,
                vis_modality_stim_0, vis_modality_stim_1,
                aud_modality_stim_0, aud_modality_stim_1,
                batch_size)

    trial.add('input', -1, ons=cue_on, offs=response_off, strengths=trial.expand(context_HL))

    # Halassa-style cue-to-rule reversal: silently flip cue-to-modality mapping for target
    # computation only. Input rule-id channel (above) stays at +1 so the reversal is not
    # readable from the input. The model must discover the new mapping from feedback.
    reversal_polarity = -1.0 if config.get('reversal', False) else 1.0

    if not config.get('ambiguous_stim', False):
        cue_effective = c_cue * context_HL * reversal_polarity
        output_target0 = 1. * (cue_effective > batch_0)*(mean_vis_0 > mean_vis_1)
        output_target1 = 1. * (cue_effective > batch_0)*(mean_vis_0 <= mean_vis_1)
        output_target2 = 1. * (cue_effective <= batch_0)*(np.abs(mean_aud_0) > np.abs(mean_aud_1))
        output_target3 = 1. * (cue_effective <= batch_0)*(np.abs(mean_aud_0) <= np.abs(mean_aud_1))
        output_targets = {0: output_target0, 1: output_target1, 2: output_target2, 3: output_target3}

    n_out = config.get('n_output', 4)
    for ch in range(n_out):
        trial.add('out', ch, ons=response_on, offs=response_off, strengths=output_targets[ch])

    ############################## mask
    mask_ons_map = {
        'cueOn': cue_on, 'delayOn': cue_off,
        'stimOn': stim1_on, 'respOn': response_on,
    }
    mask_on = mask_ons_map[config['mask_start']]
    for ch in range(n_out):
        trial.add('cost_mask', ch, ons=mask_on, offs=response_off, strengths=trial.expand(1.))


    # NOTE: reversal_polarity already flips cue_effective above when config['reversal']=True
    target_choice =    1*(cue_effective > batch_0)*(mean_vis_0 > mean_vis_1) \
                      +2*(cue_effective > batch_0)*(mean_vis_0 <= mean_vis_1) \
                      +3*(cue_effective <=batch_0)*(np.abs(mean_aud_0) > np.abs(mean_aud_1)) \
                      +4*(cue_effective <=batch_0)*(np.abs(mean_aud_0) <= np.abs(mean_aud_1))

    # Wrong-context target: what the answer would be if network attended wrong modality
    # In reversal mode, this is the OLD correct answer = perseveration target.
    wrong_ctx_target_vis = 1*(mean_vis_0 > mean_vis_1) + 2*(mean_vis_0 <= mean_vis_1)
    wrong_ctx_target_aud = 3*(np.abs(mean_aud_0) > np.abs(mean_aud_1)) + 4*(np.abs(mean_aud_0) <= np.abs(mean_aud_1))
    wrong_ctx_choice = np.where(
        target_choice <= 2,  # correct is visual → wrong would be auditory
        wrong_ctx_target_aud,
        wrong_ctx_target_vis  # correct is auditory → wrong would be visual
    )

    if config.get('ambiguous_stim', False):
        # Override target_choice to match conjunction class (1-indexed)
        K = config.get('n_projections', 2)
        n_classes = 2 ** K
        target_choice = label_array + 1  # 1-indexed
        # Swap class = full bit-complement (binding reversal)
        wrong_ctx_choice = n_classes - label_array  # 1-indexed: complement + 1
        # Store conflict flags for diagnostic
        trial.is_conflicting = is_conflicting

    if config.get('cue_timing', 'early') == 'retrocue':
        trial.epochs = {
            'fix': (None, stim1_on),
            'stimulus': (stim1_on, stim1_off),
            'wm_delay': (stim1_off, cue_on),  # WM maintenance period (no input)
            'cue_stimulus': (cue_on, cue_off),  # kept for generate_trials() compat
            'late_cue': (cue_on, cue_off),
            'response': (response_on, response_off)
        }
    elif config.get('cue_timing', 'early') == 'late':
        trial.epochs = {
            'fix': (None, stim1_on),
            'stimulus': (stim1_on, stim1_off),
            'cue_stimulus': (cue_on, cue_off),  # kept for generate_trials() compat
            'late_cue': (cue_on, cue_off),
            'response': (response_on, response_off)
        }
    else:
        trial.epochs = {'fix': (None, stim1_on),
                        'cue_stimulus':(cue_on, cue_off),
                        'stimulus': (stim1_on, stim1_off),
                        'response': (response_on, response_off)}

    trial.cue_timing = config.get('cue_timing', 'early')
    trial.strength_cue = c_cue
    trial.context_RDM = context_RDM
    trial.context_HL = context_HL
    trial.strength_0    = batch_0
    trial.mean_vis_0 = mean_vis_0
    trial.mean_vis_1 = mean_vis_1
    trial.mean_aud_0 = mean_aud_0
    trial.mean_aud_1 = mean_aud_1
    trial.gamma_bar_vis = gamma_bar_vis
    trial.gamma_bar_aud = gamma_bar_aud
    trial.c_vis = c_vis
    trial.c_aud = c_aud


    trial.batch_0 = batch_0
    trial.p_coh = p_coh

    trial.output_targets = output_targets
    for ch_idx in range(min(4, len(output_targets))):
        setattr(trial, f'output_target{ch_idx}', output_targets[ch_idx])

    trial.target_choice = target_choice
    trial.wrong_ctx_choice = wrong_ctx_choice
    trial.reversal = bool(config.get('reversal', False))
    trial.reversal_polarity = float(reversal_polarity)

    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    return trial

def _BIND_task(config, mode, **kwargs):
    '''
    N-stream conjunction task. All modalities are relevant.
    The network must make N binary decisions and report their conjunction.

    Parametric difficulty via bind_n_streams (default 2):
        N=2: 4 outputs (visual + auditory) — backward compatible
        N=3: 8 outputs (visual + auditory + tactile)
        N=4: 16 outputs — exponential conjunction space

    Output label encoding (binary positional):
        label = sum(stream_k_stronger * 2^(N-1-k) for k in range(N))
        N=2: 0=both_stronger, 1=vis_strong_aud_weak, 2=vis_weak_aud_strong, 3=both_weak

    Channel layout (negative indices from end of input):
        Stimulus: 2N channels at -(3N) to -(N+1), two per stream
        Context:  N channels at -N to -1, one per stream
        N=2: stim at -6,-5,-4,-3; context at -2,-1 (matches original exactly)
    '''
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']
    N = config.get('bind_n_streams', 2)
    n_classes = 2 ** N

    # Timing (identical to RDM/HL)
    cue_time = int(config['cue_duration'])
    cue_delay_time = int(config['cue_delay'])
    cue_on = (rng.uniform(40, 40, batch_size)/dt).astype(int)
    cue_duration = int(cue_time/dt)
    cue_off = cue_on + cue_duration
    cue_delay = (rng.uniform(cue_delay_time, cue_delay_time, batch_size)/dt).astype(int)

    stim_time = int(config['stim'])
    stim1_on = cue_off + cue_delay
    stim1_during = (rng.uniform(stim_time, stim_time, batch_size)/dt).astype(int)
    stim1_off = stim1_on + stim1_during
    response_on = stim1_off

    response_duration = int(config['response_time']/dt)
    response_off = response_on + response_duration

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # Parametric coherence
    bind_coh = config.get('bind_coherence', 0.2)
    if hasattr(bind_coh, '__len__') and len(bind_coh) == 2:
        coh_mag = rng.uniform(bind_coh[0], bind_coh[1], batch_size)
    else:
        coh_mag = np.full(batch_size, float(bind_coh))

    if mode not in ('random', 'random_validate'):
        raise ValueError('Unknown mode: ' + str(mode))

    stim_scale = config['stim_std']
    p_coh = rng.choice([config['p_coh']])

    # Per-stream baselines: alternate sign so streams are distinguishable
    # Stream 0 (visual): baseline ~+1.0
    # Stream 1 (auditory): baseline ~-1.0
    # Stream 2+: alternate +1.0, -1.0
    stream_baselines = []
    for k in range(N):
        if k % 2 == 0:
            stream_baselines.append(rng.uniform(0.9, 1.1, batch_size))
        else:
            stream_baselines.append(rng.uniform(-0.9, -1.1, batch_size))

    # Per-stream coherence and stimulus generation
    stream_c = []       # coherence per stream [N, batch_size]
    stream_mean_0 = []  # mean for option 0
    stream_mean_1 = []  # mean for option 1
    stream_stronger = []  # boolean: is option 0 stronger?
    stream_stim_0 = []  # sampled stimulus for option 0
    stream_stim_1 = []  # sampled stimulus for option 1

    # Confusable pairings: force some trials where streams have anti-correlated
    # coherence signs, creating specific swap-error opportunities.
    # E.g., if visual is +coherence and auditory is -coherence, a swap error
    # would confuse which modality had which sign.
    confusable_frac = config.get('bind_confusable_fraction', 0.0)
    use_confusable = (confusable_frac > 0 and N >= 2)

    for k in range(N):
        c_k = rng.choice([-1.0, 1.0], (batch_size,)) * coh_mag
        stream_c.append(c_k)
        mean_0 = stream_baselines[k] + c_k
        mean_1 = stream_baselines[k] - c_k
        stream_mean_0.append(mean_0)
        stream_mean_1.append(mean_1)
        # "stronger" comparison: for positive baselines use direct comparison,
        # for negative baselines use absolute value (matches original BIND logic)
        if k % 2 == 0:
            stronger = (mean_0 > mean_1)
        else:
            stronger = (np.abs(mean_0) > np.abs(mean_1))
        stream_stronger.append(stronger)
        stream_stim_0.append(rng.normal(loc=mean_0, scale=stim_scale, size=batch_size))
        stream_stim_1.append(rng.normal(loc=mean_1, scale=stim_scale, size=batch_size))

    # Apply confusable pairings: force anti-correlated coherence signs on a
    # fraction of trials. This makes independent-marginal strategies produce
    # binding errors because the streams' coherence directions are adversarial.
    if use_confusable:
        n_confusable = int(batch_size * confusable_frac)
        confusable_mask = np.zeros(batch_size, dtype=bool)
        confusable_idx = rng.choice(batch_size, n_confusable, replace=False)
        confusable_mask[confusable_idx] = True
        # For confusable trials: flip stream 1's coherence sign relative to stream 0
        # This creates trials where vis=+coh, aud=-coh (or vice versa)
        if N >= 2:
            stream_c[1][confusable_mask] = -stream_c[0][confusable_mask]
            # Recompute stream 1 means and stimuli for confusable trials
            mean_0_new = stream_baselines[1][confusable_mask] + stream_c[1][confusable_mask]
            mean_1_new = stream_baselines[1][confusable_mask] - stream_c[1][confusable_mask]
            stream_mean_0[1][confusable_mask] = mean_0_new
            stream_mean_1[1][confusable_mask] = mean_1_new
            stream_stronger[1][confusable_mask] = (
                np.abs(mean_0_new) > np.abs(mean_1_new))
            stream_stim_0[1][confusable_mask] = rng.normal(
                loc=mean_0_new, scale=stim_scale, size=n_confusable)
            stream_stim_1[1][confusable_mask] = rng.normal(
                loc=mean_1_new, scale=stim_scale, size=n_confusable)

    # Add stimulus inputs: 2 channels per stream
    # Channel layout: -(3N) + 2k and -(3N) + 2k + 1 for stream k
    for k in range(N):
        ch_0 = -(3 * N) + 2 * k
        ch_1 = -(3 * N) + 2 * k + 1
        trial.add('input', ch_0, ons=stim1_on, offs=stim1_off, strengths=stream_stim_0[k])
        trial.add('input', ch_1, ons=stim1_on, offs=stim1_off, strengths=stream_stim_1[k])

    # Context cue channels: one per stream at -N to -1
    bind_regime = config.get('bind_regime', 'both')
    if bind_regime == 'mixed' and N == 2:
        # Mixed regime only supported for N=2 (backward compat)
        regime_mix = config.get('bind_regime_mix', [1, 1, 2])
        regime_probs = np.array(regime_mix, dtype=float)
        regime_probs /= regime_probs.sum()
        regime_ids = rng.choice([0, 1, 2], size=batch_size, p=regime_probs)
        ctx_ch_m2 = np.where((regime_ids == 0) | (regime_ids == 2), 1.0, 0.0)
        ctx_ch_m1 = np.where((regime_ids == 1) | (regime_ids == 2), 1.0, 0.0)
        trial.add('input', -2, ons=cue_on, offs=response_off, strengths=ctx_ch_m2)
        trial.add('input', -1, ons=cue_on, offs=response_off, strengths=ctx_ch_m1)
    elif bind_regime == 'attend_v' and N == 2:
        regime_ids = np.zeros(batch_size, dtype=int)
        trial.add('input', -2, ons=cue_on, offs=response_off, strengths=np.ones(batch_size))
        trial.add('input', -1, ons=cue_on, offs=response_off, strengths=np.zeros(batch_size))
    elif bind_regime == 'attend_a' and N == 2:
        regime_ids = np.ones(batch_size, dtype=int)
        trial.add('input', -2, ons=cue_on, offs=response_off, strengths=np.zeros(batch_size))
        trial.add('input', -1, ons=cue_on, offs=response_off, strengths=np.ones(batch_size))
    else:
        # 'both' (default) — all context channels ON
        regime_ids = np.full(batch_size, N, dtype=int)  # N = attend-all
        for k in range(N):
            trial.add('input', -N + k, ons=cue_on, offs=response_off, strengths=np.ones(batch_size))

    # Cue noise
    cue_noise_std = config.get('cue_noise_std', 0.0)
    if cue_noise_std > 0:
        for i in range(batch_size):
            t_start = int(cue_on[i])
            t_end = int(response_off[i])
            n_steps = t_end - t_start
            for k in range(N):
                trial.x[t_start:t_end, i, -N + k] += rng.normal(0, cue_noise_std, n_steps)

    # Conjunction labels: binary positional encoding
    # label = sum(stream_k_stronger * 2^(N-1-k) for k in range(N))
    labels = np.zeros(batch_size, dtype=int)
    for k in range(N):
        labels += stream_stronger[k].astype(int) * (2 ** (N - 1 - k))

    # Output targets (one-hot over 2^N classes)
    for c in range(n_classes):
        target_c = (labels == c).astype(float)
        trial.add('out', c, ons=response_on, offs=response_off, strengths=target_c)

    # Cost mask
    if config['mask_start'] == 'cueOn':
        mask_on = cue_on
    elif config['mask_start'] == 'delayOn':
        mask_on = cue_off
    elif config['mask_start'] == 'stimOn':
        mask_on = stim1_on
    elif config['mask_start'] == 'respOn':
        mask_on = response_on
    else:
        mask_on = response_on
    for ch in range(n_classes):
        trial.add('cost_mask', ch, ons=mask_on, offs=response_off, strengths=trial.expand(1.))

    # Target choice (1-indexed for compatibility)
    target_choice = labels + 1

    # Trial metadata
    trial.epochs = {'fix': (None, stim1_on),
                    'cue_stimulus': (cue_on, cue_off),
                    'stimulus': (stim1_on, stim1_off),
                    'response': (response_on, response_off)}

    trial.strength_cue = np.ones(batch_size)
    trial.strength_0 = np.zeros(batch_size)
    trial.batch_0 = np.zeros(batch_size)
    trial.context_RDM = 1
    trial.context_HL = 1

    # N-stream metadata
    trial.bind_n_streams = N
    trial.regime_ids = regime_ids
    trial.bind_coherence = coh_mag
    trial.cue_noise_std = cue_noise_std
    trial.stream_stronger = stream_stronger  # list of N boolean arrays
    trial.stream_mean_0 = stream_mean_0
    trial.stream_mean_1 = stream_mean_1
    trial.stream_c = stream_c
    trial.stream_baselines = stream_baselines

    # Backward-compat aliases for N=2 analysis code
    if N >= 1:
        trial.mean_vis_0 = stream_mean_0[0]
        trial.mean_vis_1 = stream_mean_1[0]
        trial.gamma_bar_vis = stream_baselines[0]
        trial.c_vis = stream_c[0]
        trial.vis_stronger = stream_stronger[0]
    if N >= 2:
        trial.mean_aud_0 = stream_mean_0[1]
        trial.mean_aud_1 = stream_mean_1[1]
        trial.gamma_bar_aud = stream_baselines[1]
        trial.c_aud = stream_c[1]
        trial.aud_stronger = stream_stronger[1]

    trial.target_choice = target_choice
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()
    trial.p_coh = p_coh

    return trial


def _SC_BIND_task(config, mode, **kwargs):
    '''
    Shared-Channel BIND: both streams arrive on the SAME 2 input channels,
    separated by time within the stimulus epoch.

    Key difference vs BIND: streams share channels -6,-5 instead of having
    separate channel pairs. This prevents spatial partitioning — the network
    must use temporal separation to bind features to streams.

    Timing (N=2, stim=200ms, dt=20ms → 10 frames):
        Stim-A: stim_on to stim_on+5 (100ms) — one stream on channels -6,-5
        Stim-B: stim_on+5 to stim_off (100ms) — other stream on channels -6,-5
        50% of trials: stream order randomly swapped

    Regime: attend-both only (simplest case for proving shared-channel binding).
    Output: 4AFC conjunction label (same as BIND).
    '''
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']
    N = config.get('bind_n_streams', 2)
    n_classes = 2 ** N

    # Timing (identical to BIND)
    cue_time = int(config['cue_duration'])
    cue_delay_time = int(config['cue_delay'])
    cue_on = (rng.uniform(40, 40, batch_size)/dt).astype(int)
    cue_duration = int(cue_time/dt)
    cue_off = cue_on + cue_duration
    cue_delay = (rng.uniform(cue_delay_time, cue_delay_time, batch_size)/dt).astype(int)

    stim_time = int(config['stim'])
    stim1_on = cue_off + cue_delay
    stim1_during = (rng.uniform(stim_time, stim_time, batch_size)/dt).astype(int)
    stim1_off = stim1_on + stim1_during
    response_on = stim1_off

    response_duration = int(config['response_time']/dt)
    response_off = response_on + response_duration

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # Parametric coherence (same as BIND)
    bind_coh = config.get('bind_coherence', 0.2)
    if hasattr(bind_coh, '__len__') and len(bind_coh) == 2:
        coh_mag = rng.uniform(bind_coh[0], bind_coh[1], batch_size)
    else:
        coh_mag = np.full(batch_size, float(bind_coh))

    if mode not in ('random', 'random_validate'):
        raise ValueError('Unknown mode: ' + str(mode))

    stim_scale = config['stim_std']

    # Per-stream baselines (same as BIND)
    stream_baselines = []
    for k in range(N):
        if k % 2 == 0:
            stream_baselines.append(rng.uniform(0.9, 1.1, batch_size))
        else:
            stream_baselines.append(rng.uniform(-0.9, -1.1, batch_size))

    # Per-stream coherence and stimulus generation (same as BIND)
    stream_c = []
    stream_mean_0 = []
    stream_mean_1 = []
    stream_stronger = []
    stream_stim_0 = []
    stream_stim_1 = []

    confusable_frac = config.get('bind_confusable_fraction', 0.0)
    use_confusable = (confusable_frac > 0 and N >= 2)

    for k in range(N):
        c_k = rng.choice([-1.0, 1.0], (batch_size,)) * coh_mag
        stream_c.append(c_k)
        mean_0 = stream_baselines[k] + c_k
        mean_1 = stream_baselines[k] - c_k
        stream_mean_0.append(mean_0)
        stream_mean_1.append(mean_1)
        if k % 2 == 0:
            stronger = (mean_0 > mean_1)
        else:
            stronger = (np.abs(mean_0) > np.abs(mean_1))
        stream_stronger.append(stronger)
        stream_stim_0.append(rng.normal(loc=mean_0, scale=stim_scale, size=batch_size))
        stream_stim_1.append(rng.normal(loc=mean_1, scale=stim_scale, size=batch_size))

    # Confusable pairings (same as BIND)
    if use_confusable:
        n_confusable = int(batch_size * confusable_frac)
        confusable_mask = np.zeros(batch_size, dtype=bool)
        confusable_idx = rng.choice(batch_size, n_confusable, replace=False)
        confusable_mask[confusable_idx] = True
        if N >= 2:
            stream_c[1][confusable_mask] = -stream_c[0][confusable_mask]
            mean_0_new = stream_baselines[1][confusable_mask] + stream_c[1][confusable_mask]
            mean_1_new = stream_baselines[1][confusable_mask] - stream_c[1][confusable_mask]
            stream_mean_0[1][confusable_mask] = mean_0_new
            stream_mean_1[1][confusable_mask] = mean_1_new
            stream_stronger[1][confusable_mask] = (
                np.abs(mean_0_new) > np.abs(mean_1_new))
            stream_stim_0[1][confusable_mask] = rng.normal(
                loc=mean_0_new, scale=stim_scale, size=n_confusable)
            stream_stim_1[1][confusable_mask] = rng.normal(
                loc=mean_1_new, scale=stim_scale, size=n_confusable)

    # =========================================================================
    # SHARED CHANNELS: both streams on -6,-5, separated by time
    # =========================================================================
    ch_0 = -(3 * N)      # -6 for N=2
    ch_1 = -(3 * N) + 1  # -5 for N=2

    # Split stimulus epoch into two halves
    half_dur = stim1_during // 2  # 5 frames each for 10-frame stim

    # Randomize stream order: 50% of trials swap which stream comes first
    swap = rng.random(batch_size) < 0.5

    # Stream 0 timing: first half if not swapped, second half if swapped
    s0_on = np.where(swap, stim1_on + half_dur, stim1_on)
    s0_off = np.where(swap, stim1_off, stim1_on + half_dur)
    # Stream 1 timing: second half if not swapped, first half if swapped
    s1_on = np.where(swap, stim1_on, stim1_on + half_dur)
    s1_off = np.where(swap, stim1_on + half_dur, stim1_off)

    # Add stimuli — both streams on same channels, different time windows
    trial.add('input', ch_0, ons=s0_on, offs=s0_off, strengths=stream_stim_0[0])
    trial.add('input', ch_1, ons=s0_on, offs=s0_off, strengths=stream_stim_1[0])
    trial.add('input', ch_0, ons=s1_on, offs=s1_off, strengths=stream_stim_0[1])
    trial.add('input', ch_1, ons=s1_on, offs=s1_off, strengths=stream_stim_1[1])

    # Context cues: attend-both only (both channels ON)
    regime_ids = np.full(batch_size, N, dtype=int)
    for k in range(N):
        trial.add('input', -N + k, ons=cue_on, offs=response_off,
                  strengths=np.ones(batch_size))

    # Cue noise
    cue_noise_std = config.get('cue_noise_std', 0.0)
    if cue_noise_std > 0:
        for i in range(batch_size):
            t_start = int(cue_on[i])
            t_end = int(response_off[i])
            n_steps = t_end - t_start
            for k in range(N):
                trial.x[t_start:t_end, i, -N + k] += rng.normal(0, cue_noise_std, n_steps)

    # Conjunction labels (same as BIND)
    labels = np.zeros(batch_size, dtype=int)
    for k in range(N):
        labels += stream_stronger[k].astype(int) * (2 ** (N - 1 - k))

    # Output targets (one-hot over 2^N classes)
    for c in range(n_classes):
        target_c = (labels == c).astype(float)
        trial.add('out', c, ons=response_on, offs=response_off, strengths=target_c)

    # Cost mask
    if config['mask_start'] == 'cueOn':
        mask_on = cue_on
    elif config['mask_start'] == 'delayOn':
        mask_on = cue_off
    elif config['mask_start'] == 'stimOn':
        mask_on = stim1_on
    elif config['mask_start'] == 'respOn':
        mask_on = response_on
    else:
        mask_on = response_on
    for ch in range(n_classes):
        trial.add('cost_mask', ch, ons=mask_on, offs=response_off, strengths=trial.expand(1.))

    # Target choice (1-indexed for compatibility)
    target_choice = labels + 1

    # Trial metadata
    trial.epochs = {'fix': (None, stim1_on),
                    'cue_stimulus': (cue_on, cue_off),
                    'stimulus': (stim1_on, stim1_off),
                    'response': (response_on, response_off)}

    trial.strength_cue = np.ones(batch_size)
    trial.strength_0 = np.zeros(batch_size)
    trial.batch_0 = np.zeros(batch_size)
    trial.context_RDM = 1
    trial.context_HL = 1

    # SC-BIND specific metadata
    trial.bind_n_streams = N
    trial.regime_ids = regime_ids
    trial.bind_coherence = coh_mag
    trial.cue_noise_std = cue_noise_std
    trial.stream_stronger = stream_stronger
    trial.stream_mean_0 = stream_mean_0
    trial.stream_mean_1 = stream_mean_1
    trial.stream_c = stream_c
    trial.stream_baselines = stream_baselines
    trial.stream_order_swapped = swap  # SC-BIND: which trials had swapped order

    # Backward-compat aliases for N=2 analysis code
    if N >= 1:
        trial.mean_vis_0 = stream_mean_0[0]
        trial.mean_vis_1 = stream_mean_1[0]
        trial.gamma_bar_vis = stream_baselines[0]
        trial.c_vis = stream_c[0]
        trial.vis_stronger = stream_stronger[0]
    if N >= 2:
        trial.mean_aud_0 = stream_mean_0[1]
        trial.mean_aud_1 = stream_mean_1[1]
        trial.gamma_bar_aud = stream_baselines[1]
        trial.c_aud = stream_c[1]
        trial.aud_stronger = stream_stronger[1]

    trial.target_choice = target_choice
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()
    trial.p_coh = rng.choice([config['p_coh']])

    return trial


def _COB_task(config, mode, **kwargs):
    '''
    Concurrent Overlapping Binding (COB): both streams on the SAME 2 input
    channels SIMULTANEOUSLY, distinguished only by temporal modulation.

    Two encoding modes (hp['cob_encoding']):
        'antipodal':  streams alternate on shared channels (100ms each).
                      Easier — serves as sanity check for shared-channel binding.
        'quadrature': streams arrive simultaneously, separated by sin/cos
                      carrier with OU-autocorrelated evidence + amplitude jitter.
                      The real scientific test — forces phase-based demultiplexing.

    Channel layout (using last channels of n_input, same as BIND):
        Stimulus: 2 shared channels (ch -4, -3) — both streams here
        Context:  2 channels (ch -2, -1) — attend cues (kept for first round)

    Trial timeline (same as BIND/SC-BIND):
        Fixation → Cue → Delay → Stimulus (shared channels) → Response

    Output: 4AFC conjunction label (same as BIND).
    '''
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']
    N = config.get('bind_n_streams', 2)
    n_classes = 2 ** N

    cob_encoding = config.get('cob_encoding', 'antipodal')
    cob_freq = config.get('cob_freq', 40.0)  # Carrier frequency (Hz)
    cob_ou_alpha = config.get('cob_ou_alpha', 0.15)  # OU autocorrelation per frame
    cob_ou_sigma = config.get('cob_ou_sigma', 0.3)  # OU noise scale
    cob_carrier_jitter = config.get('cob_carrier_jitter', 0.1)  # Carrier amplitude jitter

    # Timing (identical to BIND)
    cue_time = int(config['cue_duration'])
    cue_delay_time = int(config['cue_delay'])
    cue_on = (rng.uniform(40, 40, batch_size) / dt).astype(int)
    cue_duration = int(cue_time / dt)
    cue_off = cue_on + cue_duration
    cue_delay = (rng.uniform(cue_delay_time, cue_delay_time, batch_size) / dt).astype(int)

    stim_time = int(config['stim'])
    stim1_on = cue_off + cue_delay
    stim1_during = (rng.uniform(stim_time, stim_time, batch_size) / dt).astype(int)
    stim1_off = stim1_on + stim1_during
    response_on = stim1_off

    response_duration = int(config['response_time'] / dt)
    response_off = response_on + response_duration

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # Parametric coherence (same as BIND)
    bind_coh = config.get('bind_coherence', 0.2)
    if hasattr(bind_coh, '__len__') and len(bind_coh) == 2:
        coh_mag = rng.uniform(bind_coh[0], bind_coh[1], batch_size)
    else:
        coh_mag = np.full(batch_size, float(bind_coh))

    if mode not in ('random', 'random_validate'):
        raise ValueError('Unknown mode: ' + str(mode))

    stim_scale = config['stim_std']

    # Per-stream baselines (same as BIND)
    stream_baselines = []
    for k in range(N):
        if k % 2 == 0:
            stream_baselines.append(rng.uniform(0.9, 1.1, batch_size))
        else:
            stream_baselines.append(rng.uniform(-0.9, -1.1, batch_size))

    # Per-stream coherence: mean evidence per stream
    stream_c = []
    stream_mean_0 = []
    stream_mean_1 = []
    stream_stronger = []

    confusable_frac = config.get('bind_confusable_fraction', 0.0)
    use_confusable = (confusable_frac > 0 and N >= 2)

    for k in range(N):
        c_k = rng.choice([-1.0, 1.0], (batch_size,)) * coh_mag
        stream_c.append(c_k)
        mean_0 = stream_baselines[k] + c_k
        mean_1 = stream_baselines[k] - c_k
        stream_mean_0.append(mean_0)
        stream_mean_1.append(mean_1)
        if k % 2 == 0:
            stronger = (mean_0 > mean_1)
        else:
            stronger = (np.abs(mean_0) > np.abs(mean_1))
        stream_stronger.append(stronger)

    # Confusable pairings (same as BIND)
    if use_confusable:
        n_confusable = int(batch_size * confusable_frac)
        confusable_mask = np.zeros(batch_size, dtype=bool)
        confusable_idx = rng.choice(batch_size, n_confusable, replace=False)
        confusable_mask[confusable_idx] = True
        if N >= 2:
            stream_c[1][confusable_mask] = -stream_c[0][confusable_mask]
            mean_0_new = stream_baselines[1][confusable_mask] + stream_c[1][confusable_mask]
            mean_1_new = stream_baselines[1][confusable_mask] - stream_c[1][confusable_mask]
            stream_mean_0[1][confusable_mask] = mean_0_new
            stream_mean_1[1][confusable_mask] = mean_1_new
            stream_stronger[1][confusable_mask] = (
                np.abs(mean_0_new) > np.abs(mean_1_new))

    # =========================================================================
    # SHARED CHANNELS: both streams on ch -4, -3
    # =========================================================================
    ch_0 = -4  # Shared stimulus channel 0
    ch_1 = -3  # Shared stimulus channel 1

    cob_aux_ev = None  # Will be set by quadrature encoder for aux temporal loss
    cob_phi = None  # Will be set by quadrature encoder for demodulation

    if cob_encoding == 'antipodal':
        # -------------------------------------------------------------------
        # ANTIPODAL: streams alternate on shared channels (like SC-BIND but
        # channels are shared instead of per-stream)
        # -------------------------------------------------------------------
        half_dur = stim1_during // 2

        # Randomize stream order: 50% swap which stream comes first
        swap = rng.random(batch_size) < 0.5

        s0_on = np.where(swap, stim1_on + half_dur, stim1_on)
        s0_off = np.where(swap, stim1_off, stim1_on + half_dur)
        s1_on = np.where(swap, stim1_on, stim1_on + half_dur)
        s1_off = np.where(swap, stim1_on + half_dur, stim1_off)

        # Stream 0 evidence (per-trial constant, noisy sample)
        stim_0_ch0 = rng.normal(loc=stream_mean_0[0], scale=stim_scale, size=batch_size)
        stim_0_ch1 = rng.normal(loc=stream_mean_1[0], scale=stim_scale, size=batch_size)
        # Stream 1 evidence
        stim_1_ch0 = rng.normal(loc=stream_mean_0[1], scale=stim_scale, size=batch_size)
        stim_1_ch1 = rng.normal(loc=stream_mean_1[1], scale=stim_scale, size=batch_size)

        # Add both streams on same channels, different time windows
        trial.add('input', ch_0, ons=s0_on, offs=s0_off, strengths=stim_0_ch0)
        trial.add('input', ch_1, ons=s0_on, offs=s0_off, strengths=stim_0_ch1)
        trial.add('input', ch_0, ons=s1_on, offs=s1_off, strengths=stim_1_ch0)
        trial.add('input', ch_1, ons=s1_on, offs=s1_off, strengths=stim_1_ch1)

    elif cob_encoding == 'quadrature':
        # -------------------------------------------------------------------
        # QUADRATURE: both streams arrive simultaneously, separated by
        # sin/cos carrier. Evidence is OU-autocorrelated + carrier jitter.
        # -------------------------------------------------------------------
        # For each trial, generate frame-by-frame OU evidence for each stream,
        # then modulate by sin/cos carrier and sum onto shared channels.
        dt_sec = dt / 1000.0  # Convert ms to seconds for carrier frequency
        cob_random_phase = config.get('cob_random_phase', False)

        # Pre-allocate per-frame evidence for auxiliary temporal loss
        # Shape: [stim_frames, batch_size, N] — signed evidence per stream
        max_stim = int((stim1_off - stim1_on).max())
        cob_aux_ev = np.zeros((max_stim, batch_size, N), dtype='float32')

        # Pre-allocate per-trial phase offsets for demodulation
        cob_phi = np.zeros(batch_size, dtype='float32')

        for i in range(batch_size):
            t_on = int(stim1_on[i])
            t_off = int(stim1_off[i])
            n_frames = t_off - t_on

            # OU process for stream 0 evidence (2 channels: option 0 and option 1)
            # Mean is the coherence signal; noise is autocorrelated
            ev_0_ch0 = np.zeros(n_frames)  # Stream 0, channel 0
            ev_0_ch1 = np.zeros(n_frames)  # Stream 0, channel 1
            ev_1_ch0 = np.zeros(n_frames)  # Stream 1, channel 0
            ev_1_ch1 = np.zeros(n_frames)  # Stream 1, channel 1

            # Initialize OU at the mean
            ev_0_ch0[0] = stream_mean_0[0][i]
            ev_0_ch1[0] = stream_mean_1[0][i]
            ev_1_ch0[0] = stream_mean_0[1][i]
            ev_1_ch1[0] = stream_mean_1[1][i]

            # OU dynamics: dx = alpha*(mean - x)*dt + sigma*dW
            alpha = cob_ou_alpha
            sigma = cob_ou_sigma
            for t in range(1, n_frames):
                ev_0_ch0[t] = (1 - alpha) * ev_0_ch0[t-1] + alpha * stream_mean_0[0][i] + sigma * rng.randn()
                ev_0_ch1[t] = (1 - alpha) * ev_0_ch1[t-1] + alpha * stream_mean_1[0][i] + sigma * rng.randn()
                ev_1_ch0[t] = (1 - alpha) * ev_1_ch0[t-1] + alpha * stream_mean_0[1][i] + sigma * rng.randn()
                ev_1_ch1[t] = (1 - alpha) * ev_1_ch1[t-1] + alpha * stream_mean_1[1][i] + sigma * rng.randn()

            # Store per-frame evidence for auxiliary temporal loss
            # Per-stream signed evidence difference (option 0 - option 1)
            cob_aux_ev[:n_frames, i, 0] = ev_0_ch0 - ev_0_ch1  # Stream 0 evidence
            cob_aux_ev[:n_frames, i, 1] = ev_1_ch0 - ev_1_ch1  # Stream 1 evidence

            # Time vector for carrier (relative to stimulus onset)
            t_vec = np.arange(n_frames) * dt_sec  # seconds

            # Random per-trial phase offset (prevents static demodulation)
            phi = rng.uniform(0, 2 * np.pi) if cob_random_phase else 0.0
            cob_phi[i] = phi  # Store for demodulation

            # Sin/cos carriers with amplitude jitter
            carrier_sin = np.sin(2 * np.pi * cob_freq * t_vec + phi)
            carrier_cos = np.cos(2 * np.pi * cob_freq * t_vec + phi)

            # Amplitude jitter: per-frame multiplicative noise on carriers
            jitter_sin = 1.0 + cob_carrier_jitter * rng.randn(n_frames)
            jitter_cos = 1.0 + cob_carrier_jitter * rng.randn(n_frames)
            carrier_sin = carrier_sin * jitter_sin
            carrier_cos = carrier_cos * jitter_cos

            # Modulate evidence by carriers and sum onto shared channels
            # ch_0 gets: stream0_evidence_ch0 * sin + stream1_evidence_ch0 * cos
            # ch_1 gets: stream0_evidence_ch1 * sin + stream1_evidence_ch1 * cos
            trial.x[t_on:t_off, i, ch_0] = ev_0_ch0 * carrier_sin + ev_1_ch0 * carrier_cos
            trial.x[t_on:t_off, i, ch_1] = ev_0_ch1 * carrier_sin + ev_1_ch1 * carrier_cos

    else:
        raise ValueError(f'Unknown cob_encoding: {cob_encoding}')

    # Context cues: attend-both (both channels ON)
    bind_regime = config.get('bind_regime', 'both')
    if bind_regime == 'both' or bind_regime == 'mixed':
        # For COB, default to attend-both (gating handles the rest)
        regime_ids = np.full(batch_size, N, dtype=int)
        for k in range(N):
            trial.add('input', -N + k, ons=cue_on, offs=response_off,
                      strengths=np.ones(batch_size))
    elif bind_regime == 'attend_v' and N == 2:
        regime_ids = np.zeros(batch_size, dtype=int)
        trial.add('input', -2, ons=cue_on, offs=response_off, strengths=np.ones(batch_size))
        trial.add('input', -1, ons=cue_on, offs=response_off, strengths=np.zeros(batch_size))
    elif bind_regime == 'attend_a' and N == 2:
        regime_ids = np.ones(batch_size, dtype=int)
        trial.add('input', -2, ons=cue_on, offs=response_off, strengths=np.zeros(batch_size))
        trial.add('input', -1, ons=cue_on, offs=response_off, strengths=np.ones(batch_size))
    else:
        regime_ids = np.full(batch_size, N, dtype=int)
        for k in range(N):
            trial.add('input', -N + k, ons=cue_on, offs=response_off,
                      strengths=np.ones(batch_size))

    # Cue noise
    cue_noise_std = config.get('cue_noise_std', 0.0)
    if cue_noise_std > 0:
        for i in range(batch_size):
            t_start = int(cue_on[i])
            t_end = int(response_off[i])
            n_steps = t_end - t_start
            for k in range(N):
                trial.x[t_start:t_end, i, -N + k] += rng.normal(0, cue_noise_std, n_steps)

    # Conjunction labels (same as BIND)
    labels = np.zeros(batch_size, dtype=int)
    for k in range(N):
        labels += stream_stronger[k].astype(int) * (2 ** (N - 1 - k))

    # Output targets (one-hot over 2^N classes)
    for c in range(n_classes):
        target_c = (labels == c).astype(float)
        trial.add('out', c, ons=response_on, offs=response_off, strengths=target_c)

    # Cost mask
    if config['mask_start'] == 'cueOn':
        mask_on = cue_on
    elif config['mask_start'] == 'delayOn':
        mask_on = cue_off
    elif config['mask_start'] == 'stimOn':
        mask_on = stim1_on
    elif config['mask_start'] == 'respOn':
        mask_on = response_on
    else:
        mask_on = response_on
    for ch in range(n_classes):
        trial.add('cost_mask', ch, ons=mask_on, offs=response_off, strengths=trial.expand(1.))

    # Target choice (1-indexed for compatibility)
    target_choice = labels + 1

    # Trial metadata
    trial.epochs = {'fix': (None, stim1_on),
                    'cue_stimulus': (cue_on, cue_off),
                    'stimulus': (stim1_on, stim1_off),
                    'response': (response_on, response_off)}

    trial.strength_cue = np.ones(batch_size)
    trial.strength_0 = np.zeros(batch_size)
    trial.batch_0 = np.zeros(batch_size)
    trial.context_RDM = 1
    trial.context_HL = 1

    # COB-specific metadata
    trial.cob_aux_evidence = cob_aux_ev if cob_encoding == 'quadrature' else None
    trial.bind_n_streams = N
    trial.regime_ids = regime_ids
    trial.bind_coherence = coh_mag
    trial.cue_noise_std = cue_noise_std
    trial.stream_stronger = stream_stronger
    trial.stream_mean_0 = stream_mean_0
    trial.stream_mean_1 = stream_mean_1
    trial.stream_c = stream_c
    trial.stream_baselines = stream_baselines
    trial.cob_encoding = cob_encoding
    trial.cob_freq = cob_freq
    trial.cob_phi = cob_phi  # Per-trial phase for demod (None for non-quadrature)

    # Backward-compat aliases for N=2 analysis code
    if N >= 1:
        trial.mean_vis_0 = stream_mean_0[0]
        trial.mean_vis_1 = stream_mean_1[0]
        trial.gamma_bar_vis = stream_baselines[0]
        trial.c_vis = stream_c[0]
        trial.vis_stronger = stream_stronger[0]
    if N >= 2:
        trial.mean_aud_0 = stream_mean_0[1]
        trial.mean_aud_1 = stream_mean_1[1]
        trial.gamma_bar_aud = stream_baselines[1]
        trial.c_aud = stream_c[1]
        trial.aud_stronger = stream_stronger[1]

    trial.target_choice = target_choice
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()
    trial.p_coh = rng.choice([config['p_coh']])

    return trial


def _BIND_PROBE_task(config, mode, **kwargs):
    '''
    Retro-cued binding probe task for L×M mechanism validation.

    Encode 2 items sequentially on SHARED input channels, maintain across
    delay, probe with one feature value, report the paired feature.

    Each item has two features (visual, auditory), drawn from 4 discrete
    values {0,1,2,3}. Items are constrained to differ on BOTH dimensions
    so that content-addressed matching is unambiguous and swap errors are
    always observable.

    Timeline:
        fix → cue → delay1 → item1 → gap → item2 → delay2 → probe → response

    Channel layout (reuses existing n_input=72):
        ch -6, -5: visual features (2 channels, cardinal direction encoding)
        ch -4, -3: auditory features (2 channels, cardinal direction encoding)
        ch -2: visual-probe context (1.0 when visual modality is probed)
        ch -1: auditory-probe context (1.0 when auditory modality is probed)

    Feature encoding (4 values on 2 channels, cardinal directions):
        Value 0: ( s,  0)
        Value 1: ( 0,  s)
        Value 2: (-s,  0)
        Value 3: ( 0, -s)
        where s = bind_probe_feature_scale (default 0.5)

    Probe: re-presents one feature value on the probed modality's channels.
    Model must match probe to a stored item and report the partner feature.

    Output: 4 classes = partner feature value (0, 1, 2, 3)

    Trial types:
        Single-item (~30%): only item1 encoded, probe always matches item1
        Two-item (~70%): both items encoded, partner values enforced different

    Swap error analysis:
        With 4 partner values and enforced-different constraint, every swap
        produces a distinct wrong answer. swap_targets metadata identifies
        the non-target item's partner value for each trial.
    '''
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']

    if mode not in ('random', 'random_validate'):
        raise ValueError('Unknown mode: ' + str(mode))

    # Feature encoding parameters
    n_values = config.get('bind_probe_n_values', 4)
    feature_scale = config.get('bind_probe_feature_scale', 0.5)
    single_frac = config.get('bind_probe_single_frac', 0.3)

    # Feature encoding lookup: 4 cardinal directions in 2D
    feature_encoding = np.array([
        [ feature_scale,  0.0],            # Value 0: East
        [ 0.0,            feature_scale],  # Value 1: North
        [-feature_scale,  0.0],            # Value 2: West
        [ 0.0,           -feature_scale],  # Value 3: South
    ])  # shape (4, 2)

    # --- Timing (all in frames, fixed across batch) ---
    fix_dur = int(config.get('bind_probe_fix', 40) / dt)
    cue_dur = int(config.get('bind_probe_cue_dur', 200) / dt)
    delay1_dur = int(config.get('bind_probe_delay1', 200) / dt)
    encode_dur = int(config.get('bind_probe_encode_dur', config['stim']) / dt)
    gap_dur = int(config.get('bind_probe_gap', 100) / dt)
    delay2_dur = int(config.get('bind_probe_delay2', 400) / dt)
    probe_dur = int(config.get('bind_probe_probe_dur', config['stim']) / dt)
    response_dur = int(config['response_time'] / dt)

    # Epoch boundaries (per-batch arrays for Trial.add compatibility)
    fix_on = np.zeros(batch_size, dtype=int)
    cue_on = fix_on + fix_dur
    cue_off = cue_on + cue_dur
    item1_on = cue_off + delay1_dur
    item1_off = item1_on + encode_dur
    item2_on = item1_off + gap_dur
    item2_off = item2_on + encode_dur
    probe_on = item2_off + delay2_dur
    probe_off = probe_on + probe_dur
    response_on = probe_off
    response_off = response_on + response_dur

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # --- Generate trial content ---

    # Trial type: single-item vs two-item
    is_single = rng.random(batch_size) < single_frac
    is_two_item = ~is_single

    # Generate items as abstract (itemA, itemB) then randomize encoding order
    # This prevents the network from using temporal position as a static partition cue
    itemA_vis = rng.randint(0, n_values, batch_size)
    itemA_aud = rng.randint(0, n_values, batch_size)

    # Item B features: must differ from item A on BOTH dimensions
    # (ensures content-addressed matching is unambiguous for either probe modality)
    itemB_vis = np.zeros(batch_size, dtype=int)
    itemB_aud = np.zeros(batch_size, dtype=int)
    for i in range(batch_size):
        vis_options = [v for v in range(n_values) if v != itemA_vis[i]]
        itemB_vis[i] = rng.choice(vis_options)
        aud_options = [v for v in range(n_values) if v != itemA_aud[i]]
        itemB_aud[i] = rng.choice(aud_options)

    # Anti-partition: randomize which abstract item encodes first vs second
    # On ~50% of two-item trials, itemA encodes first; on ~50%, itemB encodes first
    # This prevents "subpop A = first item, subpop B = second item" static partitioning
    encode_order_swap = rng.random(batch_size) < 0.5  # True = swap order
    encode_order_swap[is_single] = False  # single-item: always encode itemA first

    item1_vis = np.where(encode_order_swap, itemB_vis, itemA_vis)
    item1_aud = np.where(encode_order_swap, itemB_aud, itemA_aud)
    item2_vis = np.where(encode_order_swap, itemA_vis, itemB_vis)
    item2_aud = np.where(encode_order_swap, itemA_aud, itemB_aud)

    # Probe modality: 0=visual, 1=auditory
    probe_modality = rng.randint(0, 2, batch_size)

    # Which ABSTRACT item is probed: 0=itemA, 1=itemB
    probe_abstract = rng.randint(0, 2, batch_size)
    probe_abstract[is_single] = 0  # single-item trials always probe itemA

    # Map abstract probe to encoding position (0=item1, 1=item2)
    # If order was swapped: itemA is item2, itemB is item1
    probe_item = np.where(
        encode_order_swap,
        1 - probe_abstract,  # swapped: itemA→pos2(=1), itemB→pos1(=0)
        probe_abstract       # normal: itemA→pos1(=0), itemB→pos2(=1)
    )

    # --- Compute labels and swap targets ---
    # Labels are based on ABSTRACT item identity, not encoding position.
    # If visual probe: model sees visual feature → must report auditory partner
    # If auditory probe: model sees auditory feature → must report visual partner
    labels = np.zeros(batch_size, dtype=int)
    swap_targets = np.full(batch_size, -1, dtype=int)  # -1 = no swap possible

    # Vectorized label computation using abstract items (order-invariant)
    vis_probeA = (probe_modality == 0) & (probe_abstract == 0)  # probe itemA's visual
    vis_probeB = (probe_modality == 0) & (probe_abstract == 1)  # probe itemB's visual
    aud_probeA = (probe_modality == 1) & (probe_abstract == 0)  # probe itemA's auditory
    aud_probeB = (probe_modality == 1) & (probe_abstract == 1)  # probe itemB's auditory

    # Visual probe → report auditory partner of probed abstract item
    labels[vis_probeA] = itemA_aud[vis_probeA]
    labels[vis_probeB] = itemB_aud[vis_probeB]
    # Auditory probe → report visual partner of probed abstract item
    labels[aud_probeA] = itemA_vis[aud_probeA]
    labels[aud_probeB] = itemB_vis[aud_probeB]

    # Swap targets = partner value of the NON-probed abstract item (two-item only)
    two_visA = vis_probeA & is_two_item
    two_visB = vis_probeB & is_two_item
    two_audA = aud_probeA & is_two_item
    two_audB = aud_probeB & is_two_item

    swap_targets[two_visA] = itemB_aud[two_visA]   # probed A → swap is B's partner
    swap_targets[two_visB] = itemA_aud[two_visB]   # probed B → swap is A's partner
    swap_targets[two_audA] = itemB_vis[two_audA]
    swap_targets[two_audB] = itemA_vis[two_audB]

    # --- Encode inputs ---

    # Context cue: which modality will be probed (on for entire trial after cue)
    vis_ctx = (probe_modality == 0).astype(float)
    aud_ctx = (probe_modality == 1).astype(float)
    trial.add('input', -2, ons=cue_on, offs=response_off, strengths=vis_ctx)
    trial.add('input', -1, ons=cue_on, offs=response_off, strengths=aud_ctx)

    # Item 1 encoding on shared stim channels
    item1_vis_enc = feature_encoding[item1_vis]  # (batch_size, 2)
    item1_aud_enc = feature_encoding[item1_aud]  # (batch_size, 2)
    trial.add('input', -6, ons=item1_on, offs=item1_off, strengths=item1_vis_enc[:, 0])
    trial.add('input', -5, ons=item1_on, offs=item1_off, strengths=item1_vis_enc[:, 1])
    trial.add('input', -4, ons=item1_on, offs=item1_off, strengths=item1_aud_enc[:, 0])
    trial.add('input', -3, ons=item1_on, offs=item1_off, strengths=item1_aud_enc[:, 1])

    # Item 2 encoding (zero for single-item trials)
    item2_vis_enc = feature_encoding[item2_vis]  # (batch_size, 2)
    item2_aud_enc = feature_encoding[item2_aud]  # (batch_size, 2)
    item2_vis_enc[is_single] = 0.0
    item2_aud_enc[is_single] = 0.0
    trial.add('input', -6, ons=item2_on, offs=item2_off, strengths=item2_vis_enc[:, 0])
    trial.add('input', -5, ons=item2_on, offs=item2_off, strengths=item2_vis_enc[:, 1])
    trial.add('input', -4, ons=item2_on, offs=item2_off, strengths=item2_aud_enc[:, 0])
    trial.add('input', -3, ons=item2_on, offs=item2_off, strengths=item2_aud_enc[:, 1])

    # Probe encoding: re-present one feature value on the probed modality's channels
    # Determine which feature value is presented as probe
    probe_feature_val = np.where(
        probe_modality == 0,
        np.where(probe_item == 0, item1_vis, item2_vis),
        np.where(probe_item == 0, item1_aud, item2_aud)
    )
    probe_enc = feature_encoding[probe_feature_val]  # (batch_size, 2)

    # Visual probe: only visual channels active during probe
    vis_probe_str0 = np.zeros(batch_size)
    vis_probe_str1 = np.zeros(batch_size)
    vis_mask = (probe_modality == 0)
    vis_probe_str0[vis_mask] = probe_enc[vis_mask, 0]
    vis_probe_str1[vis_mask] = probe_enc[vis_mask, 1]
    trial.add('input', -6, ons=probe_on, offs=probe_off, strengths=vis_probe_str0)
    trial.add('input', -5, ons=probe_on, offs=probe_off, strengths=vis_probe_str1)

    # Auditory probe: only auditory channels active during probe
    aud_probe_str0 = np.zeros(batch_size)
    aud_probe_str1 = np.zeros(batch_size)
    aud_mask = (probe_modality == 1)
    aud_probe_str0[aud_mask] = probe_enc[aud_mask, 0]
    aud_probe_str1[aud_mask] = probe_enc[aud_mask, 1]
    trial.add('input', -4, ons=probe_on, offs=probe_off, strengths=aud_probe_str0)
    trial.add('input', -3, ons=probe_on, offs=probe_off, strengths=aud_probe_str1)

    # --- Output targets (one-hot over 4 classes) ---
    for c in range(4):
        target_c = (labels == c).astype(float)
        trial.add('out', c, ons=response_on, offs=response_off, strengths=target_c)

    # --- Cost mask ---
    mask_start = config.get('mask_start', 'respOn')
    if mask_start == 'probeOn':
        mask_on = probe_on
    elif mask_start == 'stimOn':
        mask_on = item1_on
    elif mask_start == 'respOn':
        mask_on = response_on
    else:
        mask_on = response_on
    for ch in range(4):
        trial.add('cost_mask', ch, ons=mask_on, offs=response_off,
                  strengths=trial.expand(1.))

    # --- Trial metadata ---
    trial.epochs = {
        'fix': (fix_on, cue_on),
        'cue_stimulus': (cue_on, cue_off),
        'delay1': (cue_off, item1_on),
        'item1': (item1_on, item1_off),
        'gap': (item1_off, item2_on),
        'item2': (item2_on, item2_off),
        'delay2': (item2_off, probe_on),
        'probe': (probe_on, probe_off),
        'response': (response_on, response_off),
    }

    # Required by generate_trials() backward compat
    trial.p_coh = config.get('p_coh', 0.92)
    trial.strength_cue = np.ones(batch_size)
    trial.strength_0 = np.zeros(batch_size)
    trial.batch_0 = np.zeros(batch_size)
    trial.context_RDM = 1
    trial.context_HL = 1

    target_choice = labels + 1  # 1-indexed
    trial.target_choice = target_choice
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    # BIND_PROBE-specific metadata for swap error analysis
    trial.labels = labels
    trial.swap_targets = swap_targets        # partner value of non-target item (-1 if single)
    trial.is_single = is_single              # True for single-item trials
    trial.is_two_item = is_two_item
    trial.probe_modality = probe_modality    # 0=visual, 1=auditory
    trial.probe_item = probe_item            # 0=item1(encoding pos), 1=item2(encoding pos)
    trial.probe_abstract = probe_abstract    # 0=itemA, 1=itemB (abstract identity)
    trial.encode_order_swap = encode_order_swap  # True if itemB encoded first
    trial.item1_vis = item1_vis              # features as encoded (position 1)
    trial.item1_aud = item1_aud
    trial.item2_vis = item2_vis              # features as encoded (position 2)
    trial.item2_aud = item2_aud
    trial.itemA_vis = itemA_vis              # abstract item A features
    trial.itemA_aud = itemA_aud
    trial.itemB_vis = itemB_vis              # abstract item B features
    trial.itemB_aud = itemB_aud
    trial.n_values = n_values
    trial.feature_encoding = feature_encoding

    return trial


def RDM_task(config, mode, **kwargs):
    return _RDM_task(config, mode, **kwargs)

def HL_task(config, mode, **kwargs):
    return _HL_task(config, mode, **kwargs)

def BIND_task(config, mode, **kwargs):
    return _BIND_task(config, mode, **kwargs)

def SC_BIND_task(config, mode, **kwargs):
    return _SC_BIND_task(config, mode, **kwargs)

def BIND_PROBE_task(config, mode, **kwargs):
    return _BIND_PROBE_task(config, mode, **kwargs)

def COB_task(config, mode, **kwargs):
    return _COB_task(config, mode, **kwargs)


# =============================================================================
# PHASE STRESS TEST (PST) — Multiplexed dual-dimension task for M-gating validation
# =============================================================================

def _PST_task(config, mode, **kwargs):
    """
    Phase Stress Test: Dual-dimension concurrent evidence for M-gating validation.

    Same trial skeleton as Zhang 4AFC (cue → delay → stimulus → response):
    - Cue epoch: Context cue with uncertainty manipulation (L-gating anchor)
    - Delay epoch: Working memory requirement
    - Stimulus epoch: TWO concurrent evidence dimensions (dim1, dim2) requiring
                      phase-based demultiplexing (M-gating anchor)
    - Response epoch: 4AFC based on signs of both dimensions (++, +-, -+, --)

    Error decomposition stays Zhang-compatible: rule errors + sensory errors (dim1/dim2/both)

    Key parameters (via kwargs or config):
        cue_uncertainty: float [0,1], 0=ambiguous cue, 1=clear cue (L-gating test)
        stimulus_coherence: float [0,1], evidence SNR (difficulty)
        dim_overlap: float [0,1], temporal overlap of dimensions (M-gating test)
                     0 = sequential presentation, 1 = fully concurrent

    Output encoding:
        class = 2 * dim1_positive + dim2_positive
        0: (dim1+, dim2+), 1: (dim1+, dim2-), 2: (dim1-, dim2+), 3: (dim1-, dim2-)
    """
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']

    # Timing (Zhang-compatible)
    cue_time = int(config['cue_duration'])
    cue_delay_time = int(config['cue_delay'])
    cue_on = (rng.uniform(40, 40, batch_size) / dt).astype(int)
    cue_duration = int(cue_time / dt)
    cue_off = cue_on + cue_duration
    cue_delay = (rng.uniform(cue_delay_time, cue_delay_time, batch_size) / dt).astype(int)

    stim_time = int(config['stim'])
    stim1_on = cue_off + cue_delay
    stim1_during = (rng.uniform(stim_time, stim_time, batch_size) / dt).astype(int)
    stim1_off = stim1_on + stim1_during
    response_on = stim1_off

    response_duration = int(config['response_time'] / dt)
    response_off = response_on + response_duration

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # Extract test parameters
    cue_uncertainty = kwargs.get('cue_uncertainty', 1.0)  # L-gating test: 0=ambiguous, 1=clear
    stimulus_coherence = kwargs.get('stimulus_coherence', 1.0)  # Evidence SNR
    dim_overlap = kwargs.get('dim_overlap', 1.0)  # M-gating test: temporal overlap

    # Generate cue direction (±1)
    if mode in ('random', 'random_validate'):
        scale_cue = config.get('scale_PST', config.get('scale_HL', 1.0))
        c_cue = rng.choice([-1.0, 1.0], (batch_size,)) * scale_cue
        p_coh = config.get('p_coh', 1.0)
    elif mode == 'test1':
        p_coh = kwargs.get('p_coh', 1.0)
        c_cue = kwargs.get('c_cue', rng.choice([-1.0, 1.0], (batch_size,)))
        if not hasattr(c_cue, '__iter__'):
            c_cue = np.array([c_cue] * batch_size)
    else:
        raise ValueError('Unknown mode: ' + str(mode))

    # Scale cue by uncertainty (L-gating manipulation)
    effective_cue = c_cue * cue_uncertainty

    # Generate dimension evidence (two independent binary decisions)
    dim1_sign = rng.choice([-1, 1], (batch_size,))  # Sign of dimension 1
    dim2_sign = rng.choice([-1, 1], (batch_size,))  # Sign of dimension 2

    # Evidence strength with noise
    stim_std = config.get('stim_std', 0.1)
    base_evidence = config.get('pst_base_evidence', 0.2)

    # Dim1 and Dim2 evidence magnitudes
    dim1_evidence = base_evidence * stimulus_coherence * dim1_sign
    dim2_evidence = base_evidence * stimulus_coherence * dim2_sign

    # Add noise
    dim1_stim = rng.normal(loc=dim1_evidence, scale=stim_std, size=batch_size)
    dim2_stim = rng.normal(loc=dim2_evidence, scale=stim_std, size=batch_size)

    # --- CUE INPUT ---
    # Use cue channels (first n_ring_RDM channels for RDM-style cue)
    cue_dim = config.get('n_ring_RDM', 16)
    for i in range(int(cue_dim * p_coh)):
        trial.add('input', i, ons=cue_on, offs=cue_off, strengths=effective_cue)

    # --- STIMULUS INPUT ---
    # Temporal overlap control for M-gating test:
    # dim_overlap=1.0: both dims fully concurrent (requires phase demuxing)
    # dim_overlap=0.0: sequential (no overlap, easier)

    stim_frames = stim1_off[0] - stim1_on[0]
    if dim_overlap >= 1.0:
        # Fully concurrent: both dims on entire stimulus epoch
        dim1_on = stim1_on
        dim1_off = stim1_off
        dim2_on = stim1_on
        dim2_off = stim1_off
    else:
        # Partial overlap
        non_overlap = int(stim_frames * (1.0 - dim_overlap) / 2)
        dim1_on = stim1_on
        dim1_off = stim1_off - non_overlap
        dim2_on = stim1_on + non_overlap
        dim2_off = stim1_off

    # Dimension 1 input (channels -6, -5 for consistency with HL/RDM)
    trial.add('input', -6, ons=dim1_on, offs=dim1_off, strengths=dim1_stim)
    trial.add('input', -5, ons=dim1_on, offs=dim1_off, strengths=-dim1_stim)  # Opposite evidence

    # Dimension 2 input (channels -4, -3)
    trial.add('input', -4, ons=dim2_on, offs=dim2_off, strengths=dim2_stim)
    trial.add('input', -3, ons=dim2_on, offs=dim2_off, strengths=-dim2_stim)

    # Context signal (fixation)
    trial.add('input', -2, ons=cue_on, offs=response_off, strengths=trial.expand(1))

    # --- OUTPUT TARGETS ---
    # 4AFC: class = 2*dim1_positive + dim2_positive
    dim1_positive = (dim1_sign > 0).astype(float)
    dim2_positive = (dim2_sign > 0).astype(float)

    output_target0 = dim1_positive * dim2_positive           # ++
    output_target1 = dim1_positive * (1 - dim2_positive)     # +-
    output_target2 = (1 - dim1_positive) * dim2_positive     # -+
    output_target3 = (1 - dim1_positive) * (1 - dim2_positive)  # --

    trial.add('out', 0, ons=response_on, offs=response_off, strengths=output_target0)
    trial.add('out', 1, ons=response_on, offs=response_off, strengths=output_target1)
    trial.add('out', 2, ons=response_on, offs=response_off, strengths=output_target2)
    trial.add('out', 3, ons=response_on, offs=response_off, strengths=output_target3)

    # --- COST MASK ---
    mask_start = config.get('mask_start', 'respOn')
    if mask_start == 'cueOn':
        mask_on = cue_on
    elif mask_start == 'delayOn':
        mask_on = cue_off
    elif mask_start == 'stimOn':
        mask_on = stim1_on
    else:  # respOn
        mask_on = response_on

    for c in range(4):
        trial.add('cost_mask', c, ons=mask_on, offs=response_off, strengths=trial.expand(1.))

    # --- TRIAL METADATA ---
    target_choice = (2 * dim1_positive + dim2_positive).astype(int)

    trial.epochs = {
        'fix': (None, stim1_on),
        'cue_stimulus': (cue_on, cue_off),
        'delay': (cue_off, stim1_on),
        'stimulus': (stim1_on, stim1_off),
        'response': (response_on, response_off)
    }

    trial.strength_cue = c_cue
    trial.effective_cue = effective_cue
    trial.cue_uncertainty = cue_uncertainty
    trial.stimulus_coherence = stimulus_coherence
    trial.dim_overlap = dim_overlap
    trial.dim1_sign = dim1_sign
    trial.dim2_sign = dim2_sign
    trial.dim1_stim = dim1_stim
    trial.dim2_stim = dim2_stim
    trial.p_coh = p_coh

    trial.output_target0 = output_target0
    trial.output_target1 = output_target1
    trial.output_target2 = output_target2
    trial.output_target3 = output_target3

    trial.target_choice = target_choice

    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    # For Zhang-compatible error decomposition
    trial.dim1_positive = dim1_positive
    trial.dim2_positive = dim2_positive

    return trial


def PST_task(config, mode, **kwargs):
    """Phase Stress Test task wrapper."""
    return _PST_task(config, mode, **kwargs)


# =============================================================================
# LATE-SELECTION PRO/ANTI — Context-dependent remapping with late cue condition
# =============================================================================

def _LSEL_PROANTI_task(config, mode, **kwargs):
    """
    Late-Selection Dual-Stream Attention: 2AFC context-dependent stream selection.

    Two independent evidence streams presented simultaneously. Context cue
    determines which stream to attend/report. Noisy context (cue_noise_std)
    creates graded difficulty — the regime where L-gating helps.

    Early-cue trials: noisy context given during cue epoch.
    Late-cue trials: context given AFTER stimulus, requiring maintenance of
    BOTH stream DVs until context resolves.

    Channel layout (negative indices):
        ch -6, -5: Stream A evidence pair (+ev_A, -ev_A)
        ch -4, -3: Stream B evidence pair (+ev_B, -ev_B)
        ch -2: context (+1.0=attend A, -1.0=attend B) + Gaussian noise
        ch -1: late-cue flag (1.0 when late-cue trial)

    Timing (107 frames = 2140ms):
        0-1:    Fixation (40ms)
        2-41:   Cue epoch (800ms)    — EARLY: noisy context on ch-2. LATE: ch-2=0
        42-81:  Delay (800ms)
        82-91:  Stimulus (200ms)     — BOTH streams on ch-6,-5 AND ch-4,-3
        92-96:  Late-cue (100ms)     — LATE: noisy context on ch-2, flag on ch-1
        97-106: Response (200ms)     — cost_mask ON
    """
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']

    late_frac = config.get('lsel_late_frac', 0.5)
    ev_strength = config.get('lsel_evidence_strength', 0.3)
    cue_noise_std = config.get('cue_noise_std', 0.0)

    if mode not in ('random', 'random_validate'):
        raise ValueError('Unknown mode: ' + str(mode))

    # Fixed timing (107 frames total)
    cue_on = np.full(batch_size, 2, dtype=int)
    cue_off = np.full(batch_size, 42, dtype=int)
    stim_on = np.full(batch_size, 82, dtype=int)
    stim_off = np.full(batch_size, 92, dtype=int)
    late_cue_on = np.full(batch_size, 92, dtype=int)
    late_cue_off = np.full(batch_size, 97, dtype=int)
    response_on = np.full(batch_size, 97, dtype=int)
    response_off = np.full(batch_size, 107, dtype=int)

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # Per-trial random variables
    stream_A_dir = rng.choice([-1, 1], (batch_size,))  # Stream A direction
    stream_B_dir = rng.choice([-1, 1], (batch_size,))  # Stream B direction (independent)
    attend_A = rng.choice([True, False], (batch_size,))  # True=attend A, False=attend B
    is_late_cue = rng.random(batch_size) < late_frac

    # Context: +1.0 = attend A, -1.0 = attend B
    context = np.where(attend_A, 1.0, -1.0)

    # Stream A evidence on ch -6 (positive) and ch -5 (complementary)
    stim_std = config.get('stim_std', 0.1)
    ev_A_pos = rng.normal(loc=ev_strength * stream_A_dir, scale=stim_std, size=batch_size)
    ev_A_neg = rng.normal(loc=-ev_strength * stream_A_dir, scale=stim_std, size=batch_size)
    trial.add('input', -6, ons=stim_on, offs=stim_off, strengths=ev_A_pos)
    trial.add('input', -5, ons=stim_on, offs=stim_off, strengths=ev_A_neg)

    # Stream B evidence on ch -4 (positive) and ch -3 (complementary)
    ev_B_pos = rng.normal(loc=ev_strength * stream_B_dir, scale=stim_std, size=batch_size)
    ev_B_neg = rng.normal(loc=-ev_strength * stream_B_dir, scale=stim_std, size=batch_size)
    trial.add('input', -4, ons=stim_on, offs=stim_off, strengths=ev_B_pos)
    trial.add('input', -3, ons=stim_on, offs=stim_off, strengths=ev_B_neg)

    # Context cue on ch -2 (early or late) with optional Gaussian noise
    for i in range(batch_size):
        if is_late_cue[i]:
            # Late: noisy context during late-cue window
            noisy_ctx = context[i]
            if cue_noise_std > 0:
                noisy_ctx += rng.normal(0, cue_noise_std)
            trial.x[late_cue_on[i]:late_cue_off[i], i, -2] = noisy_ctx
            # Late-cue flag on ch -1
            trial.x[late_cue_on[i]:late_cue_off[i], i, -1] = 1.0
        else:
            # Early: noisy context during cue epoch (per-frame noise)
            n_frames = cue_off[i] - cue_on[i]
            if cue_noise_std > 0:
                noise = rng.normal(0, cue_noise_std, n_frames)
                trial.x[cue_on[i]:cue_off[i], i, -2] = context[i] + noise
            else:
                trial.x[cue_on[i]:cue_off[i], i, -2] = context[i]

    # Target: direction of the ATTENDED stream (left=-1→choice 0, right=+1→choice 1)
    attended_dir = np.where(attend_A, stream_A_dir, stream_B_dir)
    target_choice = np.where(attended_dir == -1, 0, 1).astype(int)

    # Output targets (2AFC)
    for c in range(2):
        target_c = (target_choice == c).astype(float)
        trial.add('out', c, ons=response_on, offs=response_off, strengths=target_c)

    # Cost mask: response window only
    for c in range(2):
        trial.add('cost_mask', c, ons=response_on, offs=response_off, strengths=trial.expand(1.))

    # Trial metadata
    trial.epochs = {
        'fix': (None, stim_on),
        'cue_stimulus': (cue_on, cue_off),
        'stimulus': (stim_on, stim_off),
        'late_cue': (late_cue_on, late_cue_off),
        'response': (response_on, response_off),
    }
    trial.p_coh = 1.0
    trial.strength_cue = context.copy()
    trial.strength_0 = np.zeros(batch_size)
    trial.context_RDM = 1
    trial.context_HL = 1
    trial.target_choice = target_choice
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    # LSEL-specific metadata
    trial.stream_A_dir = stream_A_dir
    trial.stream_B_dir = stream_B_dir
    trial.attend_A = attend_A
    trial.context = context
    trial.is_late_cue = is_late_cue
    trial.cue_noise_std = cue_noise_std
    # Streams conflict when they point in opposite directions
    trial.is_conflict = (stream_A_dir != stream_B_dir)

    return trial


def LSEL_PROANTI_task(config, mode, **kwargs):
    return _LSEL_PROANTI_task(config, mode, **kwargs)


# =============================================================================
# LATE-SELECTION TEMPORAL — Segment-queried evidence filter with swap errors
# =============================================================================

def _LSEL_TEMPORAL_task(config, mode, **kwargs):
    """
    Late-Selection Temporal Evidence Filter: 2AFC reporting queried segment.

    Stimulus is divided into N_seg temporal segments, each with independent
    evidence direction. Context cue specifies which segment to report.
    Late-cue trials require maintaining ALL segment DVs concurrently.

    Supports configurable stimulus duration (lsel_stim_frames) for phase-matching:
    longer stimulus allows cleaner phase-bin-to-segment alignment. Evidence energy
    per segment is held constant regardless of duration (guardrail: ev_strength
    scales as 1/sqrt(seg_frames) so total energy = ev_strength^2 * seg_frames is fixed).

    Segment directions are forced to be non-uniform when n_seg >= 3: at least one
    segment always differs, ensuring swap classification is unambiguous.

    Channel layout:
        ch -6, -5: evidence pair (+ev, -ev) — reused across segments
        ch -2: segment query (scaled: seg0→-1.0, seg1→0.0, seg2→+1.0 for N=3)
        ch -1: late-cue flag (1.0 when late-cue trial)

    Timing (variable total frames):
        0-1:              Fixation
        2-41:             Cue epoch           — EARLY: noisy segment query. LATE: ch-2=0
        42-81:            Delay
        82 to 82+S-1:     Stimulus (S = lsel_stim_frames, default 10)
        82+S to 82+S+4:   Late-cue (5 frames)
        82+S+5 to 82+S+14: Response (10 frames)
    """
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']

    n_seg = config.get('lsel_n_segments', 3)
    late_frac = config.get('lsel_late_frac', 0.5)
    ev_strength = config.get('lsel_evidence_strength', 0.3)
    cue_noise_std = config.get('cue_noise_std', 0.0)
    total_stim_frames = config.get('lsel_stim_frames', 10)  # default 10 = 200ms

    if mode not in ('random', 'random_validate'):
        raise ValueError('Unknown mode: ' + str(mode))

    # Timing: flexible stimulus duration shifts late-cue and response
    stim_on_frame = 82
    stim_off_frame = stim_on_frame + total_stim_frames
    late_cue_on_val = stim_off_frame
    late_cue_off_val = stim_off_frame + 5
    response_on_val = late_cue_off_val
    response_off_val = response_on_val + 10
    total_frames = response_off_val

    cue_on = np.full(batch_size, 2, dtype=int)
    cue_off = np.full(batch_size, 42, dtype=int)
    late_cue_on = np.full(batch_size, late_cue_on_val, dtype=int)
    late_cue_off = np.full(batch_size, late_cue_off_val, dtype=int)
    response_on = np.full(batch_size, response_on_val, dtype=int)
    response_off = np.full(batch_size, response_off_val, dtype=int)

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # Split stimulus frames into N_seg segments
    base_len = total_stim_frames // n_seg
    remainder = total_stim_frames % n_seg
    seg_boundaries = []  # list of (start_frame, end_frame) absolute
    f = stim_on_frame
    for s in range(n_seg):
        length = base_len + (1 if s >= n_seg - remainder else 0)
        seg_boundaries.append((f, f + length))
        f += length

    # GUARDRAIL: scale evidence per frame so total energy per segment is constant
    # Energy = ev_strength^2 * n_frames_per_seg. If default is 10 frames / 3 seg ≈ 3.3 frames,
    # keep energy at ev_strength^2 * default_frames_per_seg by scaling amplitude.
    default_frames_per_seg = 10.0 / n_seg  # reference: 10 stim frames
    actual_frames_per_seg = total_stim_frames / n_seg
    if actual_frames_per_seg > 0 and actual_frames_per_seg != default_frames_per_seg:
        energy_scale = np.sqrt(default_frames_per_seg / actual_frames_per_seg)
    else:
        energy_scale = 1.0

    # Per-trial random variables with forced uniqueness for swap disambiguation
    seg_dirs = rng.choice([-1, 1], (batch_size, n_seg))
    if n_seg >= 3:
        # Force at least one segment to differ — ensures swap classification is unambiguous
        for i in range(batch_size):
            if len(set(seg_dirs[i])) == 1:
                # Flip a random non-first segment to create conflict
                flip_idx = rng.randint(1, n_seg)
                seg_dirs[i, flip_idx] *= -1

    queried_seg = rng.randint(0, n_seg, (batch_size,))
    is_late_cue = rng.random(batch_size) < late_frac

    # Encode queried segment on ch -2: linearly spaced -1.0 to +1.0
    if n_seg == 1:
        query_values = np.zeros(batch_size)
    else:
        query_values = -1.0 + 2.0 * queried_seg / (n_seg - 1)

    # Fill evidence per segment on shared channels -6, -5
    stim_std = config.get('stim_std', 0.1)
    scaled_ev = ev_strength * energy_scale  # guardrail: constant energy per segment
    for s in range(n_seg):
        s_on = np.full(batch_size, seg_boundaries[s][0], dtype=int)
        s_off = np.full(batch_size, seg_boundaries[s][1], dtype=int)
        ev_pos = rng.normal(loc=scaled_ev * seg_dirs[:, s], scale=stim_std, size=batch_size)
        ev_neg = rng.normal(loc=-scaled_ev * seg_dirs[:, s], scale=stim_std, size=batch_size)
        trial.add('input', -6, ons=s_on, offs=s_off, strengths=ev_pos)
        trial.add('input', -5, ons=s_on, offs=s_off, strengths=ev_neg)

    # Context cue on ch -2 (early or late) with optional Gaussian noise
    for i in range(batch_size):
        if is_late_cue[i]:
            noisy_q = query_values[i]
            if cue_noise_std > 0:
                noisy_q += rng.normal(0, cue_noise_std)
            trial.x[late_cue_on[i]:late_cue_off[i], i, -2] = noisy_q
            trial.x[late_cue_on[i]:late_cue_off[i], i, -1] = 1.0
        else:
            n_frames = cue_off[i] - cue_on[i]
            if cue_noise_std > 0:
                noise = rng.normal(0, cue_noise_std, n_frames)
                trial.x[cue_on[i]:cue_off[i], i, -2] = query_values[i] + noise
            else:
                trial.x[cue_on[i]:cue_off[i], i, -2] = query_values[i]

    # Target: direction of the queried segment (left=0, right=1)
    target_choice = np.zeros(batch_size, dtype=int)
    for i in range(batch_size):
        target_choice[i] = 0 if seg_dirs[i, queried_seg[i]] == -1 else 1

    # Output targets (2AFC)
    for c in range(2):
        target_c = (target_choice == c).astype(float)
        trial.add('out', c, ons=response_on, offs=response_off, strengths=target_c)

    # Cost mask
    for c in range(2):
        trial.add('cost_mask', c, ons=response_on, offs=response_off, strengths=trial.expand(1.))

    # Check for conflict trials (not all segments same direction)
    is_conflict = np.array([len(set(seg_dirs[i])) > 1 for i in range(batch_size)])

    # Trial metadata
    trial.epochs = {
        'fix': (None, np.full(batch_size, stim_on_frame, dtype=int)),
        'cue_stimulus': (cue_on, cue_off),
        'stimulus': (np.full(batch_size, stim_on_frame, dtype=int),
                     np.full(batch_size, stim_off_frame, dtype=int)),
        'late_cue': (late_cue_on, late_cue_off),
        'response': (response_on, response_off),
    }
    trial.p_coh = 1.0
    trial.strength_cue = query_values.copy()
    trial.strength_0 = np.zeros(batch_size)
    trial.context_RDM = 1
    trial.context_HL = 1
    trial.target_choice = target_choice
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    # LSEL-specific metadata (for error taxonomy)
    trial.seg_dirs = seg_dirs           # [batch, n_seg] — direction per segment
    trial.queried_seg = queried_seg     # [batch] — which segment was queried
    trial.is_late_cue = is_late_cue     # [batch] — bool
    trial.is_conflict = is_conflict     # [batch] — any segments disagree
    trial.n_seg = n_seg
    trial.seg_boundaries = seg_boundaries
    trial.cue_noise_std = cue_noise_std
    trial.energy_scale = energy_scale   # for logging: how much ev was scaled
    trial.total_stim_frames = total_stim_frames

    return trial


def LSEL_TEMPORAL_task(config, mode, **kwargs):
    return _LSEL_TEMPORAL_task(config, mode, **kwargs)


# ============================================================================
# SEQUENTIAL MULTI-ITEM WM TASK (Approach 3, Session 38)
# Tests Lisman-Jensen gamma phase coding for multi-item working memory.
# Item A presented, then item B on SAME channels (destructive interference).
# After delay, probe reveals which item to report.
# VCs solve this: A at phase 0, B at phase 2, both maintained without interference.
# ============================================================================

def SEQ_WM_task(config, mode, **kwargs):
    return _SEQ_WM_task(config, mode, **kwargs)

def _SEQ_WM_task(config, mode, **kwargs):
    """Sequential multi-item WM with retroactive probe.

    Trial structure:
        Fixation (200ms) → Item A (200ms) → Gap (100ms) → Item B (200ms)
        → Delay (500ms) → Probe (100ms) → Response (200ms)

    Items A and B are independent 4-class stimuli on the SAME input channels.
    Probe indicates which item to report (+1=A, -1=B on a separate channel).
    Critical measure: swap errors on discordant trials (A≠B).
    """
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']

    # Timing (in ms, converted to frames via dt)
    fix_dur = int(200 / dt)
    item_dur = int(200 / dt)
    gap_dur = int(100 / dt)
    delay_dur = int(500 / dt)
    probe_dur = int(100 / dt)
    resp_dur = int(200 / dt)

    # Epoch boundaries (frame indices)
    fix_on = 0
    fix_off = fix_dur
    itemA_on = fix_off
    itemA_off = itemA_on + item_dur
    gap_on = itemA_off
    gap_off = gap_on + gap_dur
    itemB_on = gap_off
    itemB_off = itemB_on + item_dur
    delay_on = itemB_off
    delay_off = delay_on + delay_dur
    probe_on = delay_off
    probe_off = probe_on + probe_dur
    resp_on = probe_off
    resp_off = resp_on + resp_dur

    xtdim = resp_off
    trial = Trial(config, xtdim, batch_size)

    # Generate items: each is a 4-class label (0,1,2,3)
    # Encoding: class = 2 * vis_choice + aud_choice (vis∈{0,1}, aud∈{0,1})
    item_A = rng.randint(0, 4, batch_size)  # [B] integers 0-3
    item_B = rng.randint(0, 4, batch_size)  # [B] integers 0-3

    # Probe: which item to report (0=A, 1=B), balanced
    probe_which = rng.randint(0, 2, batch_size)  # [B] 0 or 1

    # Target: the probed item's class
    target = np.where(probe_which == 0, item_A, item_B)  # [B]

    # Track discordance for error analysis
    discordant = (item_A != item_B)
    trial.discordant = discordant
    trial.item_A = item_A
    trial.item_B = item_B
    trial.probe_which = probe_which

    # Evidence strength
    base_evidence = config.get('pst_base_evidence', 0.2)
    stim_std = config.get('stim_std', 0.1)

    # Encode items as 4-channel stimulus (channels -6,-5,-4,-3)
    # Class 0: [+e, 0, +e, 0], Class 1: [+e, 0, 0, +e]
    # Class 2: [0, +e, +e, 0], Class 3: [0, +e, 0, +e]
    def encode_item(item_labels):
        """Convert class labels to 4-channel stimulus [B, 4]."""
        vis = (item_labels < 2).astype(float)  # classes 0,1 → vis=1; classes 2,3 → vis=0
        aud = (item_labels % 2 == 0).astype(float)  # classes 0,2 → aud=1; classes 1,3 → aud=0
        ch = np.zeros((batch_size, 4))
        ch[:, 0] = vis * base_evidence  # vis_left
        ch[:, 1] = (1 - vis) * base_evidence  # vis_right
        ch[:, 2] = aud * base_evidence  # aud_left
        ch[:, 3] = (1 - aud) * base_evidence  # aud_right
        return ch

    stim_A = encode_item(item_A)  # [B, 4]
    stim_B = encode_item(item_B)  # [B, 4]

    # Add stimulus noise
    if kwargs.get('noise_on', True):
        stim_A += rng.normal(0, stim_std, stim_A.shape)
        stim_B += rng.normal(0, stim_std, stim_B.shape)

    # Apply stimuli to input channels (SAME channels for both items)
    stim_channels = [-6, -5, -4, -3]
    for ch_offset, ch_idx in enumerate(stim_channels):
        # Item A epoch
        trial.add('input', ch_idx, ons=np.full(batch_size, itemA_on),
                  offs=np.full(batch_size, itemA_off),
                  strengths=stim_A[:, ch_offset])
        # Item B epoch (SAME channels — creates interference)
        trial.add('input', ch_idx, ons=np.full(batch_size, itemB_on),
                  offs=np.full(batch_size, itemB_off),
                  strengths=stim_B[:, ch_offset])

    # Probe signal on channel -2: +1 = report A, -1 = report B
    probe_signal = np.where(probe_which == 0, 1.0, -1.0)
    trial.add('input', -2, ons=np.full(batch_size, probe_on),
              offs=np.full(batch_size, probe_off),
              strengths=probe_signal)

    # Fixation signal on channel -1 (active during fixation + delay)
    trial.add('input', -1, ons=np.full(batch_size, fix_on),
              offs=np.full(batch_size, resp_off),
              strengths=trial.expand(1.0))

    # Target output (4-class, response window only)
    for b in range(batch_size):
        trial.y[resp_on:resp_off, b, target[b]] = 1.0

    # Cost mask (response window only)
    for c in range(config['n_output']):
        trial.add('cost_mask', c, ons=np.full(batch_size, resp_on),
                  offs=np.full(batch_size, resp_off),
                  strengths=trial.expand(1.0))

    trial.epochs = {
        'fixation': (np.full(batch_size, fix_on), np.full(batch_size, fix_off)),
        'item_A': (np.full(batch_size, itemA_on), np.full(batch_size, itemA_off)),
        'gap': (np.full(batch_size, gap_on), np.full(batch_size, gap_off)),
        'item_B': (np.full(batch_size, itemB_on), np.full(batch_size, itemB_off)),
        'delay': (np.full(batch_size, delay_on), np.full(batch_size, delay_off)),
        'probe': (np.full(batch_size, probe_on), np.full(batch_size, probe_off)),
        'stimulus': (np.full(batch_size, itemA_on), np.full(batch_size, itemB_off)),  # covers both items
        'response': (np.full(batch_size, resp_on), np.full(batch_size, resp_off)),
        'cue_stimulus': (np.full(batch_size, fix_on), np.full(batch_size, fix_off)),  # compat
    }

    trial.p_coh = 1.0
    trial.seq_wm = True  # Flag for error analysis

    return trial


# map string to function
# ============================================================================
# CONCURRENT HYPOTHESIS MAINTENANCE TASK (Reframed Approach 3, Session 38)
# Tests whether M-gating VCs enable maintaining competing interpretations
# of AMBIGUOUS evidence on SHARED channels. This is the inference problem,
# not the storage problem (Lisman-Jensen). Directly tests Fletcher/Frith's
# implicit assumption that the brain CAN maintain multiple hypotheses.
#
# M-failure → can't maintain alternatives → premature commitment (JTC)
# L-failure → can maintain but can't weight → aberrant precision
# ============================================================================

def HYPO_task(config, mode, **kwargs):
    return _HYPO_task(config, mode, **kwargs)

def _HYPO_task(config, mode, **kwargs):
    """Concurrent hypothesis maintenance under ambiguity.

    Two independent binary decisions (Rule A, Rule B) computed from the SAME
    2D evidence stream on SHARED input channels. A late probe reveals which
    rule to report. The network must maintain BOTH answers during the delay.

    Rule A: sign(dim1 + dim2)  — "sum" interpretation
    Rule B: sign(dim1 - dim2)  — "difference" interpretation

    These are orthogonal projections of the same 2D input. When dim1 and dim2
    have the same sign, Rule A is easy but Rule B is ambiguous (and vice versa).
    On discordant trials (Rule A and Rule B give different answers), the network
    MUST have maintained both interpretations — reporting the wrong rule's answer
    is a swap error (binding failure = M-gating signature).

    Trial structure:
        Fixation (100ms) → Evidence (400ms, noisy 2D on shared channels)
        → Delay (400ms, no input) → Probe (100ms) → Response (200ms)

    Output: 4 classes = (probed_rule) × (answer_sign)
        Class 0: probe=A, answer=positive
        Class 1: probe=A, answer=negative
        Class 2: probe=B, answer=positive
        Class 3: probe=B, answer=negative
    """
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']

    # Timing
    fix_dur = int(100 / dt)
    evidence_dur = int(config.get('hypo_evidence_dur', 400) / dt)
    delay_dur = int(config.get('hypo_delay_dur', 400) / dt)
    probe_dur = int(100 / dt)
    resp_dur = int(200 / dt)

    fix_on = 0
    fix_off = fix_dur
    ev_on = fix_off
    ev_off = ev_on + evidence_dur
    delay_on = ev_off
    delay_off = delay_on + delay_dur
    probe_on = delay_off
    probe_off = probe_on + probe_dur
    resp_on = probe_off
    resp_off = resp_on + resp_dur

    xtdim = resp_off
    trial = Trial(config, xtdim, batch_size)

    # Evidence parameters
    evidence_strength = config.get('hypo_evidence_strength', 0.15)  # mean magnitude
    evidence_noise = config.get('hypo_evidence_noise', 0.08)  # per-frame noise std

    # Ground truth: two independent binary dimensions
    dim1_sign = rng.choice([-1, 1], batch_size)  # [B]
    dim2_sign = rng.choice([-1, 1], batch_size)  # [B]

    # Rule answers (ground truth)
    rule_A_answer = ((dim1_sign + dim2_sign) > 0).astype(int)  # sign(dim1+dim2): 1=pos, 0=neg
    rule_B_answer = ((dim1_sign - dim2_sign) > 0).astype(int)  # sign(dim1-dim2): 1=pos, 0=neg
    # Handle exact zero: dim1=dim2 → rule B ambiguous, dim1=-dim2 → rule A ambiguous
    # Force to one side (doesn't matter which, just consistent)
    rule_A_answer = np.where(dim1_sign + dim2_sign == 0, 0, rule_A_answer)
    rule_B_answer = np.where(dim1_sign - dim2_sign == 0, 0, rule_B_answer)

    # Probe: which rule? (0=A, 1=B), balanced
    probe_rule = rng.randint(0, 2, batch_size)  # [B]

    # Target class: (probe_rule × 2) + (1 - answer)
    # Class 0: probe=A, positive. Class 1: probe=A, negative.
    # Class 2: probe=B, positive. Class 3: probe=B, negative.
    probed_answer = np.where(probe_rule == 0, rule_A_answer, rule_B_answer)
    target = probe_rule * 2 + (1 - probed_answer)  # 0=A+, 1=A-, 2=B+, 3=B-

    # Discordance: do Rule A and Rule B give different answers?
    discordant = (rule_A_answer != rule_B_answer)
    trial.discordant = discordant
    trial.rule_A_answer = rule_A_answer
    trial.rule_B_answer = rule_B_answer
    trial.probe_rule = probe_rule
    trial.dim1_sign = dim1_sign
    trial.dim2_sign = dim2_sign

    # Evidence stream: noisy per-frame 2D input on SHARED channels
    # Evidence stream: noisy per-frame 2D input on SHARED channels
    # Use trial.add() for consistency with other tasks (per-frame evidence via 1-frame windows)
    for t in range(evidence_dur):
        frame_idx = ev_on + t
        d1 = dim1_sign * evidence_strength + rng.normal(0, evidence_noise, batch_size)
        d2 = dim2_sign * evidence_strength + rng.normal(0, evidence_noise, batch_size)
        trial.add('input', -6, ons=np.full(batch_size, frame_idx),
                  offs=np.full(batch_size, frame_idx + 1), strengths=d1)
        trial.add('input', -5, ons=np.full(batch_size, frame_idx),
                  offs=np.full(batch_size, frame_idx + 1), strengths=d2)

    # Probe signal: +1 = Rule A, -1 = Rule B, on channel -2
    probe_signal = np.where(probe_rule == 0, 1.0, -1.0)
    trial.add('input', -2, ons=np.full(batch_size, probe_on),
              offs=np.full(batch_size, probe_off), strengths=probe_signal)

    # Fixation signal on channel -1 (on during entire trial for baseline input)
    trial.add('input', -1, ons=np.full(batch_size, fix_on),
              offs=np.full(batch_size, resp_off), strengths=trial.expand(1.0))

    # Target output (4-class, response window only)
    for b in range(batch_size):
        trial.y[resp_on:resp_off, b, target[b]] = 1.0

    # Cost mask (response window only, all output channels)
    for c in range(config['n_output']):
        trial.add('cost_mask', c, ons=np.full(batch_size, resp_on),
                  offs=np.full(batch_size, resp_off),
                  strengths=trial.expand(1.0))

    trial.epochs = {
        'fixation': (np.full(batch_size, fix_on), np.full(batch_size, fix_off)),
        'evidence': (np.full(batch_size, ev_on), np.full(batch_size, ev_off)),
        'delay': (np.full(batch_size, delay_on), np.full(batch_size, delay_off)),
        'probe': (np.full(batch_size, probe_on), np.full(batch_size, probe_off)),
        'stimulus': (np.full(batch_size, ev_on), np.full(batch_size, ev_off)),  # compat alias
        'response': (np.full(batch_size, resp_on), np.full(batch_size, resp_off)),
        'cue_stimulus': (np.full(batch_size, ev_on), np.full(batch_size, ev_off)),  # compat: needed by generate_trials
    }

    # Task metadata for diagnostics
    trial.rule_A_ambiguous = (dim1_sign + dim2_sign == 0)
    trial.rule_B_ambiguous = (dim1_sign - dim2_sign == 0)
    trial.p_coh = 1.0
    trial.hypo_task = True

    return trial


def VOLATILE_4AFC_task(config, mode, **kwargs):
    """Volatile latent-context 4AFC: context switches between trials.

    Same sensory structure as HL_task but:
    1. hidden_contexts: [batch_size] array of 0=vis/1=aud (per-element context)
    2. Cue is noisy (controlled by volatile_cue_noise kwarg)
    3. Feedback channel encodes previous trial correctness
    4. Volatility parameter controls switch rate externally

    kwargs:
        hidden_contexts: [batch_size] int array — 0=attend visual, 1=attend auditory
        prev_correct: [batch_size] bool array — was previous response correct?
        volatile_cue_noise: float — cue noise level (0=perfect, 1=pure noise)
    """
    dt = config['dt']
    n_input = config['n_input']
    rng = config['rng']
    batch_size = kwargs['batch_size']
    scale_HL = config.get('scale_HL', 1.0)

    hidden_contexts = kwargs.get('hidden_contexts', None)
    if hidden_contexts is None:
        hidden_contexts = rng.choice([0, 1], batch_size)
    prev_correct = kwargs.get('prev_correct', None)
    if prev_correct is None:
        prev_correct = np.ones(batch_size, dtype=bool)
    cue_noise = kwargs.get('volatile_cue_noise', 0.3)

    # Timing (same as HL_task)
    cue_time = int(config.get('cue_duration', 800))
    cue_delay_time = int(config.get('cue_delay', 800))
    cue_on = (rng.uniform(40, 40, batch_size) / dt).astype(int)
    cue_duration = int(cue_time / dt)
    cue_off = cue_on + cue_duration
    cue_delay = (rng.uniform(cue_delay_time, cue_delay_time, batch_size) / dt).astype(int)

    stim_time = int(config.get('stim', 200))
    stim1_on = cue_off + cue_delay
    stim1_during = (rng.uniform(stim_time, stim_time, batch_size) / dt).astype(int)
    stim1_off = stim1_on + stim1_during
    response_on = stim1_off
    response_duration = int(config.get('response_time', 200) / dt)
    response_off = response_on + response_duration

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # Stimulus generation (same as HL_task)
    gamma_bar_vis = rng.uniform(0.9, 1.1, batch_size)
    gamma_bar_aud = rng.uniform(-0.9, -1.1, batch_size)
    c_vis = rng.choice([-0.2, 0.2], (batch_size,))
    c_aud = rng.choice([-0.2, 0.2], (batch_size,))

    mean_vis_0 = gamma_bar_vis + c_vis
    mean_vis_1 = gamma_bar_vis - c_vis
    mean_aud_0 = gamma_bar_aud + c_aud
    mean_aud_1 = gamma_bar_aud - c_aud

    stim_std = config.get('stim_std', 0.1)
    vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=stim_std, size=batch_size)
    vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=stim_std, size=batch_size)
    aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=stim_std, size=batch_size)
    aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=stim_std, size=batch_size)

    # Noisy cue: per-element context signal with added noise
    # hidden_contexts: 0 = attend visual (c_cue > 0), 1 = attend auditory (c_cue < 0)
    c_cue_clean = np.where(hidden_contexts == 0,
                           scale_HL * np.ones(batch_size),
                           -scale_HL * np.ones(batch_size))
    cue_noise_signal = rng.normal(0, scale_HL * cue_noise, batch_size)
    c_cue = c_cue_clean * (1.0 - cue_noise) + cue_noise_signal

    p_coh = rng.choice([config.get('p_coh', 0.8)])
    # 2026-09-27 per-trial Mukherjee uncertainty axes (--p_coh_mix / --sparsity_mix; None = byte-identical, no RNG draw)
    _pcm = config.get('p_coh_mix', None); _spm = config.get('sparsity_mix', None)
    p_coh_arr = rng.choice(np.asarray(_pcm, dtype=float), batch_size) if _pcm else None
    spars_arr = rng.choice(np.asarray(_spm, dtype=float), batch_size) if _spm else None

    # Cue input sequences
    cue_dim = config.get('n_ring_HL', 2)
    dim_start = config.get('n_ring_RDM', 64)
    num_zero = int(cue_duration * config.get('sparsity_HL', 0.0))
    num_nonzero = cue_duration - num_zero

    HL_sequences = []
    for i in range(batch_size):
        if spars_arr is not None:
            num_zero = int(cue_duration * spars_arr[i]); num_nonzero = cue_duration - num_zero
        _pc = p_coh if p_coh_arr is None else p_coh_arr[i]
        HL_seq_h = c_cue[i] * np.ones(int(_pc * num_nonzero))
        HL_seq_l = -c_cue[i] * np.ones(num_nonzero - int(_pc * num_nonzero))
        HL_seq_zero = np.zeros(num_zero)
        HL_seq = np.concatenate((HL_seq_h, HL_seq_l, HL_seq_zero))
        np.random.shuffle(HL_seq)
        HL_sequences.append(HL_seq)
    HL_sequences = np.array(HL_sequences)

    # Cue channels
    for i in range(dim_start, dim_start + cue_dim):
        trial.add('input', i, ons=cue_on, offs=cue_off, strengths=HL_sequences)

    # Stimulus channels
    trial.add('input', -6, ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_0)
    trial.add('input', -5, ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_1)
    trial.add('input', -4, ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_0)
    trial.add('input', -3, ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_1)

    # Feedback channel: encode previous trial correctness in fixation channel
    # +1 = correct, -1 = incorrect, delivered during first 2 frames (fixation period)
    feedback_signal = np.where(prev_correct, 1.0, -1.0)
    fix_on = np.zeros(batch_size, dtype=int)
    fix_off = cue_on.copy()
    trial.add('input', -1, ons=fix_on, offs=fix_off, strengths=feedback_signal)
    # Context signal continues through response
    trial.add('input', -1, ons=cue_on, offs=response_off, strengths=trial.expand(1.0))

    # Output targets: determined by hidden_contexts (not the noisy cue)
    batch_0 = np.zeros(batch_size)
    # Visual context (hidden_contexts==0): attend visual
    is_vis = (hidden_contexts == 0).astype(float)
    is_aud = (hidden_contexts == 1).astype(float)

    output_target0 = is_vis * (mean_vis_0 > mean_vis_1)
    output_target1 = is_vis * (mean_vis_0 <= mean_vis_1)
    output_target2 = is_aud * (np.abs(mean_aud_0) > np.abs(mean_aud_1))
    output_target3 = is_aud * (np.abs(mean_aud_0) <= np.abs(mean_aud_1))

    n_out = config.get('n_output', 4)
    output_targets = {0: output_target0, 1: output_target1,
                      2: output_target2, 3: output_target3}
    for ch in range(n_out):
        trial.add('out', ch, ons=response_on, offs=response_off, strengths=output_targets[ch])

    # Cost mask
    mask_ons_map = {'cueOn': cue_on, 'delayOn': cue_off,
                    'stimOn': stim1_on, 'respOn': response_on}
    mask_on = mask_ons_map.get(config.get('mask_start', 'respOn'), response_on)
    for ch in range(n_out):
        trial.add('cost_mask', ch, ons=mask_on, offs=response_off, strengths=trial.expand(1.))

    # Target choice (1-indexed for compat)
    target_choice = (1 * output_target0 + 2 * output_target1 +
                     3 * output_target2 + 4 * output_target3)

    trial.epochs = {
        'fix': (None, cue_on),
        'cue_stimulus': (cue_on, cue_off),
        'stimulus': (stim1_on, stim1_off),
        'response': (response_on, response_off),
    }
    trial.target_choice = target_choice
    trial.p_coh = p_coh
    trial.hidden_contexts = hidden_contexts
    trial.volatile_task = True
    if p_coh_arr is not None or spars_arr is not None:
        trial.p_coh_trial = p_coh_arr; trial.sparsity_trial = spars_arr

    return trial


# =============================================================================
# HIERARCHICAL 4AFC: Meta-context (pro/anti) determines how to interpret
# lower-level cue (RDM or HL). Tests composed coordinate transforms.
# =============================================================================
_hierarchical_first_call = True

def _HIERARCHICAL_4AFC_task(config, mode, **kwargs):
    """Hierarchical 4AFC: meta-cue (pro/anti) + lower-cue (RDM or HL).

    Timing (2040ms total, matches standard 4AFC):
        Fixation:   0-40ms   (frames 0-2)
        Meta-cue:   40-240ms (frames 2-12)  — ch -2/-1 encode pro/anti
        Lower-cue:  240-840ms(frames 12-42) — RDM or HL (600ms, scaled)
        Delay:      from config['cue_delay']
        Stimulus:   from config['stim']
        Response:   from config['response_time']
        Total matches standard 4AFC for any given config.
    """
    global _hierarchical_first_call
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']
    lower_context = kwargs['lower_context']  # 'RDM' or 'HL'

    # ---- Timing (all in frames) ----
    meta_on = (rng.uniform(40, 40, batch_size) / dt).astype(int)       # frame 2
    meta_duration = int(200 / dt)  # 10 frames
    meta_off = meta_on + meta_duration                                  # frame 12

    lower_duration = int(600 / dt)  # 30 frames (scaled from 800ms standard)
    lower_on = meta_off.copy()                                          # frame 12
    lower_off = lower_on + lower_duration                               # frame 42

    cue_delay_time = int(config.get('cue_delay', 800))
    delay_frames = (rng.uniform(cue_delay_time, cue_delay_time, batch_size) / dt).astype(int)
    stim1_on = lower_off + delay_frames

    stim_time = int(config.get('stim', 200))
    stim1_during = (rng.uniform(stim_time, stim_time, batch_size) / dt).astype(int)
    stim1_off = stim1_on + stim1_during

    response_on = stim1_off
    response_duration = int(config.get('response_time', 200) / dt)
    response_off = response_on + response_duration

    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # ---- Meta-context generation ----
    n_meta = config.get('n_meta_contexts', 2)
    meta_context = rng.choice(range(n_meta), batch_size)

    # Meta-cue input on channels -2/-1. Present during meta+lower epochs (frames 2-42).
    # Zeroed during delay/stim/response (1200ms maintenance from recurrence).
    # Encoding: 2-channel continuous values that uniquely identify each meta-context.
    #   N=2: [1,0]=pro, [0,1]=anti (original binary)
    #   N=4: [0,0]=meta0, [1,0]=meta1, [0,1]=meta2, [1,1]=meta3
    if n_meta == 2:
        meta_ch0 = np.where(meta_context == 0, 1.0, 0.0)
        meta_ch1 = np.where(meta_context == 0, 0.0, 1.0)
    else:
        # N≥4: encode as 2-bit binary on channels -2/-1
        meta_ch0 = (meta_context % 2).astype(float)
        meta_ch1 = (meta_context // 2).astype(float)
    # Meta-cue uncertainty: scale meta signal + add noise (parallels cue_uncertainty for lower cue)
    meta_uncertainty = config.get('meta_uncertainty', 0.0)
    if meta_uncertainty > 0:
        meta_ch0 = meta_ch0 * (1.0 - meta_uncertainty) + rng.normal(0, 0.15 * meta_uncertainty, batch_size)
        meta_ch1 = meta_ch1 * (1.0 - meta_uncertainty) + rng.normal(0, 0.15 * meta_uncertainty, batch_size)
    trial.add('input', -2, ons=meta_on, offs=lower_off, strengths=meta_ch0)
    trial.add('input', -1, ons=meta_on, offs=lower_off, strengths=meta_ch1)

    # ---- Stimulus generation (same as standard 4AFC) ----
    gamma_bar_vis = rng.uniform(0.9, 1.1, batch_size)
    gamma_bar_aud = rng.uniform(-0.9, -1.1, batch_size)
    c_vis = rng.choice([-0.2, 0.2], (batch_size,))
    c_aud = rng.choice([-0.2, 0.2], (batch_size,))
    mean_vis_0 = gamma_bar_vis + c_vis
    mean_vis_1 = gamma_bar_vis - c_vis
    mean_aud_0 = gamma_bar_aud + c_aud
    mean_aud_1 = gamma_bar_aud - c_aud

    stim_std = config.get('stim_std', 0.1)
    vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=stim_std, size=batch_size)
    vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=stim_std, size=batch_size)
    aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=stim_std, size=batch_size)
    aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=stim_std, size=batch_size)

    # Stimulus channels (same as standard)
    trial.add('input', -6, ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_0)
    trial.add('input', -5, ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_1)
    trial.add('input', -4, ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_0)
    trial.add('input', -3, ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_1)

    # ---- Lower-cue generation (600ms, frames 12-42) ----
    cue_uncertainty = config.get('cue_uncertainty', 1.0)

    if lower_context == 'RDM':
        scale_RDM = config['scale_RDM']
        c_cue = rng.choice([-1.0 * scale_RDM, 1.0 * scale_RDM], (batch_size,))
        c_cue = c_cue * cue_uncertainty
        p_coh = rng.choice([config['p_coh']])
        # RDM cue on channels 0:n_ring_RDM (inline, like VOLATILE_4AFC)
        cue_dim = config['n_ring_RDM']
        for i in range(int(cue_dim * p_coh)):
            trial.add('input', i, ons=lower_on, offs=lower_off, strengths=c_cue)
        # RDM shuffling + sparsity (inline — generate_trials won't do it for our task name)
        shuffle_matrix = []
        for i in range(lower_duration):
            num = np.arange(cue_dim)
            np.random.shuffle(num)
            shuffle_matrix.append(num)
        x_temp = np.zeros(shape=trial.x.shape, dtype=np.float32)
        # Add angle noise on inactive RDM channels
        n_ring_RDM = config['n_ring_RDM']
        num_noise_ch = n_ring_RDM - int(n_ring_RDM * p_coh)
        if num_noise_ch > 0:
            lo0 = int(lower_on[0])
            lo_end = int(lower_off[0])
            noise = rng.uniform(-config.get('scale_random', 0.1) * scale_RDM,
                                config.get('scale_random', 0.1) * scale_RDM,
                                trial.x[lo0:lo_end, :, int(cue_dim * p_coh):n_ring_RDM].shape)
            trial.x[lo0:lo_end, :, int(cue_dim * p_coh):n_ring_RDM] = noise
        # Shuffle RDM channels per timestep
        for batch_idx in range(batch_size):
            lo0 = int(lower_on[batch_idx])
            lo_end = int(lower_off[batch_idx])
            x_temp_1 = [trial.x[i_col, batch_idx, shuffle_matrix[i_col - lo0]]
                        for i_col in range(lo0, lo_end)]
            x_temp[lo0:lo_end, batch_idx, 0:n_ring_RDM] = x_temp_1
            for i in range(-6, 0, 1):
                x_temp[:, batch_idx, i] = trial.x[:, batch_idx, i]
        trial.x = x_temp
        # Sparsity
        sparsity = config.get('sparsity_RDM', 0.0)
        if sparsity > 0:
            for batch_idx in range(batch_size):
                lo0 = int(lower_on[batch_idx])
                lo_end = int(lower_off[batch_idx])
                idxs = np.arange(lo0, lo_end)
                np.random.shuffle(idxs)
                num_zero = int(sparsity * (lo_end - lo0))
                trial.x[idxs[:num_zero], batch_idx, 0:n_ring_RDM] = 0

    elif lower_context == 'HL':
        scale_HL = config['scale_HL']
        c_cue = rng.choice([-1.0 * scale_HL, 1.0 * scale_HL], (batch_size,))
        c_cue = c_cue * cue_uncertainty
        p_coh = rng.choice([config['p_coh']])
        # HL cue on channels 64-65 (inline, generate for 600ms duration)
        cue_dim_hl = config['n_ring_HL']
        dim_start = config['n_ring_RDM']
        num_zero = int(lower_duration * config.get('sparsity_HL', 0.0))
        num_nonzero = lower_duration - num_zero
        HL_sequences = []
        for i in range(batch_size):
            HL_seq_h = c_cue[i] * np.ones(int(p_coh * num_nonzero))
            HL_seq_l = -c_cue[i] * np.ones(num_nonzero - int(p_coh * num_nonzero))
            HL_seq_zero = np.zeros(num_zero)
            HL_seq = np.concatenate((HL_seq_h, HL_seq_l, HL_seq_zero))
            np.random.shuffle(HL_seq)
            HL_sequences.append(HL_seq)
        HL_sequences = np.array(HL_sequences)
        for i in range(dim_start, dim_start + cue_dim_hl):
            trial.add('input', i, ons=lower_on, offs=lower_off, strengths=HL_sequences)
    else:
        raise ValueError(f"Unknown lower_context: {lower_context}")

    # ---- Target computation (hierarchical composition) ----
    batch_0 = rng.uniform(0.0, 0.0, batch_size)
    # Standard attend rule from lower cue (c_cue sign determines attend rule)
    attend_vision_standard = (c_cue > batch_0)

    if n_meta == 2:
        # Original: pro follows cue, anti reverses
        is_pro = (meta_context == 0)
        attend_vision = np.where(is_pro, attend_vision_standard, ~attend_vision_standard)
    else:
        # N=4: each meta-context specifies a (RDM_rule, HL_rule) pair.
        # Rule table (follow=use cue sign, reverse=flip cue sign):
        #   meta 0: follow RDM, follow HL  (uniform pro)
        #   meta 1: reverse RDM, reverse HL (uniform anti)
        #   meta 2: follow RDM, reverse HL  (cross-modality interaction)
        #   meta 3: reverse RDM, follow HL  (cross-modality interaction)
        # Meta 2 and 3 require meta × modality interaction — the key test.
        is_rdm = (lower_context == 'RDM')
        rule_table_rdm = {0: True, 1: False, 2: True, 3: False}   # follow=True, reverse=False
        rule_table_hl  = {0: True, 1: False, 2: False, 3: True}
        rule_table = rule_table_rdm if is_rdm else rule_table_hl
        follow_cue = np.array([rule_table.get(m % 4, True) for m in meta_context])
        attend_vision = np.where(follow_cue, attend_vision_standard, ~attend_vision_standard)

    attend_audition = ~attend_vision

    output_target0 = 1.0 * attend_vision * (mean_vis_0 > mean_vis_1)
    output_target1 = 1.0 * attend_vision * (mean_vis_0 <= mean_vis_1)
    output_target2 = 1.0 * attend_audition * (np.abs(mean_aud_0) > np.abs(mean_aud_1))
    output_target3 = 1.0 * attend_audition * (np.abs(mean_aud_0) <= np.abs(mean_aud_1))

    n_out = config.get('n_output', 4)
    for ch in range(n_out):
        trial.add('out', ch, ons=response_on, offs=response_off,
                  strengths=[output_target0, output_target1, output_target2, output_target3][ch])

    # Cost mask (response-only)
    mask_ons_map = {'cueOn': lower_on, 'delayOn': lower_off,
                    'stimOn': stim1_on, 'respOn': response_on}
    mask_on = mask_ons_map.get(config.get('mask_start', 'respOn'), response_on)
    for ch in range(n_out):
        trial.add('cost_mask', ch, ons=mask_on, offs=response_off, strengths=trial.expand(1.))

    # ---- Trial metadata ----
    target_choice = (1 * output_target0 + 2 * output_target1 +
                     3 * output_target2 + 4 * output_target3)

    # Wrong-meta target: what the answer would be with flipped attend rule
    attend_vision_flipped = ~attend_vision
    attend_audition_flipped = ~attend_vision_flipped
    wrong_meta_target0 = 1.0 * attend_vision_flipped * (mean_vis_0 > mean_vis_1)
    wrong_meta_target1 = 1.0 * attend_vision_flipped * (mean_vis_0 <= mean_vis_1)
    wrong_meta_target2 = 1.0 * attend_audition_flipped * (np.abs(mean_aud_0) > np.abs(mean_aud_1))
    wrong_meta_target3 = 1.0 * attend_audition_flipped * (np.abs(mean_aud_0) <= np.abs(mean_aud_1))
    wrong_meta_choice = (1 * wrong_meta_target0 + 2 * wrong_meta_target1 +
                         3 * wrong_meta_target2 + 4 * wrong_meta_target3)

    # Wrong-context target (standard modality confusion, same as standard 4AFC)
    wrong_ctx_target_vis = 1 * (mean_vis_0 > mean_vis_1) + 2 * (mean_vis_0 <= mean_vis_1)
    wrong_ctx_target_aud = 3 * (np.abs(mean_aud_0) > np.abs(mean_aud_1)) + 4 * (np.abs(mean_aud_0) <= np.abs(mean_aud_1))
    wrong_ctx_choice = np.where(target_choice <= 2, wrong_ctx_target_aud, wrong_ctx_target_vis)

    # Epochs dict — 'cue_stimulus' points to lower-cue for generate_trials compatibility
    trial.epochs = {
        'fix': (None, meta_on),
        'meta_cue': (meta_on, lower_off),       # meta signal spans meta+lower epochs
        'cue_stimulus': (lower_on, lower_off),   # REQUIRED by generate_trials
        'stimulus': (stim1_on, stim1_off),
        'response': (response_on, response_off),
    }

    trial.p_coh = p_coh
    trial.strength_cue = c_cue
    trial.target_choice = target_choice
    trial.wrong_ctx_choice = wrong_ctx_choice
    trial.wrong_meta_choice = wrong_meta_choice
    trial.meta_context = meta_context       # 0=pro, 1=anti
    trial.lower_context_name = lower_context  # 'RDM' or 'HL'
    trial.cue_direction = np.sign(c_cue)
    trial.attend_rule = np.where(attend_vision, 0, 1)  # 0=vision, 1=audition
    trial.mean_vis_0 = mean_vis_0
    trial.mean_vis_1 = mean_vis_1
    trial.mean_aud_0 = mean_aud_0
    trial.mean_aud_1 = mean_aud_1
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    # Compositional holdout mask: mark trials in the held-out meta × modality cell
    holdout = config.get('hierarchical_holdout', None)
    if holdout is not None:
        holdout_meta_str, holdout_mod = holdout.split('_', 1)
        holdout_meta_val = 0 if holdout_meta_str == 'pro' else 1
        if lower_context == holdout_mod:
            trial.holdout_mask = (meta_context == holdout_meta_val)
        else:
            trial.holdout_mask = np.zeros(batch_size, dtype=bool)
    else:
        trial.holdout_mask = np.zeros(batch_size, dtype=bool)

    # Diagnostic print (first call only)
    if _hierarchical_first_call:
        meta_dist = [int((meta_context == i).sum()) for i in range(n_meta)]
        n_attend_vis = int(attend_vision.sum())
        print(f"\n[HIERARCHICAL 4AFC] lower={lower_context} | mode={mode} | n_meta={n_meta}")
        print(f"  Timing: meta_signal={int(meta_on[0])}-{int(lower_off[0])}f "
              f"lower_cue={int(lower_on[0])}-{int(lower_off[0])}f "
              f"delay={int(lower_off[0])}-{int(stim1_on[0])}f "
              f"stim={int(stim1_on[0])}-{int(stim1_off[0])}f "
              f"resp={int(response_on[0])}-{int(response_off[0])}f")
        print(f"  Meta dist: {meta_dist} | "
              f"Attend: {n_attend_vis} vis / {batch_size - n_attend_vis} aud | "
              f"cu={cue_uncertainty}")
        _hierarchical_first_call = False

    return trial


def HIERARCHICAL_RDM_task(config, mode, **kwargs):
    kwargs['lower_context'] = 'RDM'
    return _HIERARCHICAL_4AFC_task(config, mode, **kwargs)

def HIERARCHICAL_HL_task(config, mode, **kwargs):
    kwargs['lower_context'] = 'HL'
    return _HIERARCHICAL_4AFC_task(config, mode, **kwargs)


# =============================================================================
# COMPOSITIONAL 4AFC: SCAN-inspired 3-factor operator-recombination test.
#   A. modality      ∈ {0=visual, 1=auditory}   set per wrapper
#   B. polarity      ∈ {0=pro,    1=anti}        sampled per trial
#   C. response_map  ∈ {0=std,    1=rev}         sampled per trial   (NEW)
#
# 8 combos. 7 train, 1 heldout (modality=1, polarity=1, response_map=1).
# n_input MUST be extended by +2 over the standard layout to host mapping cue.
# Layout uses NAMED CONSTANTS computed from n_input — never bare negative
# indices, since old `-2,-1` shift after the resize.
#
# Required n_input = n_ring_RDM + n_ring_HL + 4 + 2 + 2 = 74 with defaults.
#   0..n_ring_RDM-1                : RDM modality cue ring
#   n_ring_RDM..n_ring_RDM+1       : HL modality cue pair
#   stim_idx     = n_input-8..-5   : stimulus (vis_0, vis_1, aud_0, aud_1)
#   mapping_idx  = n_input-4, n_input-3 : response-mapping cue (NEW)
#   polarity_idx = n_input-2, n_input-1 : pro/anti meta-cue
# =============================================================================
_compositional_first_call = True

# Heldout combo encoded as (modality, polarity, response_map).
# Each component appears in >=3 training combos with the other two factors.
_COMPOSITIONAL_HELDOUT = (1, 1, 1)  # (auditory, anti, reversed)


def _compositional_resolve_indices(n_input, n_ring_RDM, n_ring_HL):
    """Return named cue/stim index tuples and validate the layout.

    Raises AssertionError if n_input does not match the required compositional
    layout. This is the single source of truth for channel positions — every
    cue write in _COMPOSITIONAL_4AFC_task uses these constants and never raw
    negative indices.
    """
    expected = n_ring_RDM + n_ring_HL + 4 + 2 + 2
    assert n_input == expected, (
        f"COMPOSITIONAL: n_input={n_input} != expected {expected} "
        f"(n_ring_RDM={n_ring_RDM} + n_ring_HL={n_ring_HL} + 4 stim + 2 mapping + 2 polarity). "
        "Compositional task requires +2 input channels over standard 4AFC."
    )
    polarity_idx = (n_input - 2, n_input - 1)
    mapping_idx  = (n_input - 4, n_input - 3)
    stim_idx     = (n_input - 8, n_input - 7, n_input - 6, n_input - 5)
    rdm_range    = (0, n_ring_RDM)
    hl_range     = (n_ring_RDM, n_ring_RDM + n_ring_HL)
    # Adjacency assertions — the four blocks must tile the trailing channels
    assert hl_range[1] == stim_idx[0], (
        f"COMPOSITIONAL: HL ring ends at {hl_range[1]} but stim starts at {stim_idx[0]}; "
        "layout has a gap or overlap between modality and stimulus blocks."
    )
    assert stim_idx[3] + 1 == mapping_idx[0], (
        f"COMPOSITIONAL: stim ends at {stim_idx[3]+1} but mapping starts at {mapping_idx[0]}."
    )
    assert mapping_idx[1] + 1 == polarity_idx[0], (
        f"COMPOSITIONAL: mapping ends at {mapping_idx[1]+1} but polarity starts at {polarity_idx[0]}."
    )
    assert polarity_idx[1] == n_input - 1, (
        f"COMPOSITIONAL: polarity[1]={polarity_idx[1]} != n_input-1={n_input-1}."
    )
    return rdm_range, hl_range, stim_idx, mapping_idx, polarity_idx


def _COMPOSITIONAL_4AFC_task(config, mode, **kwargs):
    """3-factor compositional 4AFC. See header comment for layout/factor spec.

    Args:
        config: hp dict. Must have n_input == n_ring_RDM + n_ring_HL + 8.
        mode: one of
            'random' | 'random_validate' : sample (polarity, response_map) per trial,
                forbidding the heldout combo for the wrapper's modality.
            'test_train_combos'          : sample only from training combos for
                this wrapper's modality (heldout excluded).
            'test_heldout'               : every trial in the heldout combo.
                Only meaningful for the HL wrapper (modality=1).
        kwargs: must include batch_size and lower_context ('RDM' or 'HL').
    """
    global _compositional_first_call
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']
    lower_context = kwargs['lower_context']  # 'RDM' or 'HL'
    modality = 0 if lower_context == 'RDM' else 1

    # ---- Cue/stim indices: named constants, no bare negatives ----
    n_input = config['n_input']
    n_ring_RDM = config['n_ring_RDM']
    n_ring_HL = config['n_ring_HL']
    rdm_range, hl_range, stim_idx, mapping_idx, polarity_idx = (
        _compositional_resolve_indices(n_input, n_ring_RDM, n_ring_HL)
    )

    # ---- Stage 2.5C config flags ----
    drop_rmap            = bool(config.get('compositional_drop_rmap', False))
    scaffold             = bool(config.get('compositional_scaffold', False))
    scaffold_modality    = bool(config.get('compositional_scaffold_modality', False))
    no_heldout           = bool(config.get('compositional_no_heldout', False))
    no_polarity_inversion = bool(config.get('compositional_no_polarity_inversion', False))
    # XOR curriculum: per-trial probability that polarity affects target.
    # 0.0 = pure raw_dir target (Step 2 mode); 1.0 = full XOR target (Step 3 mode).
    # Set per-epoch by train.py: xor_p = min(1.0, epoch / xor_warmup_epochs).
    # Ramps the substrate-destroying XOR pressure gradually so raw_dir factorization
    # forms first under raw_dir target, then is reused under XOR target.
    xor_p = float(config.get('compositional_xor_p', 1.0))
    if no_polarity_inversion:
        xor_p = 0.0  # explicit flag overrides — keep target = raw_dir always

    # ---- Combo sampling (per mode) ----
    # 3-factor: heldout = (mod, pol, rmap), default (1,1,1) = (aud, anti, rev).
    # 2-factor (drop_rmap): heldout = (mod, pol), rmap forced to 0.
    # Heldout combo is configurable via config['compositional_heldout_combo'] (tuple of 3 ints)
    # to support rotated heldout battery for collapse/bias control (e.g., hold out
    # (aud,pro,rev) instead of (aud,anti,rev) to test if results depend on which
    # combo is excluded from training).
    _hcombo = config.get('compositional_heldout_combo', _COMPOSITIONAL_HELDOUT)
    h_mod, h_pol, h_rmap_full = _hcombo
    h_rmap = 0 if drop_rmap else h_rmap_full

    if mode in ('test_heldout',):
        if no_heldout:
            raise ValueError(
                "COMPOSITIONAL: test_heldout incompatible with compositional_no_heldout=True"
            )
        if modality != h_mod:
            raise ValueError(
                f"COMPOSITIONAL: test_heldout requires modality={h_mod} "
                f"(call HL wrapper); got modality={modality}."
            )
        polarity = np.full(batch_size, h_pol, dtype=int)
        response_map = np.full(batch_size, h_rmap, dtype=int)
    else:
        # 'random', 'random_validate', 'test_train_combos', and any other mode
        # all sample from training combos. Heldout is excluded except in
        # 'test_heldout' above (or when no_heldout=True, all combos are train).
        if drop_rmap:
            all_combos = [(p, 0) for p in (0, 1)]   # (pol, rmap=0 fixed)
        else:
            all_combos = [(p, r) for p in (0, 1) for r in (0, 1)]
        if no_heldout or modality != h_mod:
            valid = all_combos
        else:
            valid = [(p, r) for (p, r) in all_combos if (p, r) != (h_pol, h_rmap)]
        idx = rng.choice(len(valid), batch_size)
        polarity = np.array([valid[i][0] for i in idx], dtype=int)
        response_map = np.array([valid[i][1] for i in idx], dtype=int)

    combo_id = (4 * modality + 2 * polarity + response_map).astype(int)
    if no_heldout:
        is_heldout = np.zeros(batch_size, dtype=int)
    else:
        is_heldout = ((modality == h_mod) & (polarity == h_pol) &
                      (response_map == h_rmap)).astype(int)

    # ---- Hard assertions on combo split (Stage 1 invariants) ----
    if mode in ('random', 'random_validate'):
        assert is_heldout.sum() == 0, (
            f"COMPOSITIONAL: heldout combo leaked into training mode={mode} "
            f"({int(is_heldout.sum())}/{batch_size} trials)"
        )
    elif mode == 'test_heldout':
        assert is_heldout.sum() == batch_size, (
            f"COMPOSITIONAL: test_heldout produced {int(is_heldout.sum())}/{batch_size} "
            f"heldout trials — sampling logic is broken."
        )
    elif mode == 'test_train_combos':
        assert is_heldout.sum() == 0, (
            f"COMPOSITIONAL: test_train_combos leaked heldout "
            f"({int(is_heldout.sum())}/{batch_size})"
        )

    # ---- Timing (mirror hierarchical: meta+lower+delay+stim+resp) ----
    meta_on = (rng.uniform(40, 40, batch_size) / dt).astype(int)        # frame 2
    meta_duration = int(200 / dt)                                        # 10 frames
    meta_off = meta_on + meta_duration                                   # frame 12
    lower_duration = int(600 / dt)                                       # 30 frames
    lower_on = meta_off.copy()                                           # frame 12
    lower_off = lower_on + lower_duration                                # frame 42
    cue_delay_time = int(config.get('cue_delay', 800))
    delay_frames = (rng.uniform(cue_delay_time, cue_delay_time, batch_size) / dt).astype(int)
    stim1_on = lower_off + delay_frames
    stim_time = int(config.get('stim', 200))
    stim1_during = (rng.uniform(stim_time, stim_time, batch_size) / dt).astype(int)
    stim1_off = stim1_on + stim1_during
    response_on = stim1_off
    response_duration = int(config.get('response_time', 200) / dt)
    response_off = response_on + response_duration
    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # ---- Polarity cue (channels polarity_idx, active during meta+lower) ----
    # Scaffold: when compositional_scaffold=True, the cue stays ON through response_off
    # to remove WM maintenance demand (Stage 2.5C). Default: cue OFF after lower epoch.
    cue_offs = response_off if scaffold else lower_off
    polarity_ch0 = np.where(polarity == 0, 1.0, 0.0)  # pro = [1,0]
    polarity_ch1 = np.where(polarity == 0, 0.0, 1.0)  # anti = [0,1]
    trial.add('input', polarity_idx[0], ons=meta_on, offs=cue_offs, strengths=polarity_ch0)
    trial.add('input', polarity_idx[1], ons=meta_on, offs=cue_offs, strengths=polarity_ch1)

    # ---- Response-mapping cue (NEW; channels mapping_idx, same window) ----
    # In 3-factor mode (drop_rmap=False), this writes [1,0] for std or [0,1] for rev.
    # Bug #19 fix: in 2-factor mode (drop_rmap=True), response_map is always 0,
    # so the cue is a constant [1,0] for every trial — non-informative. Skip the write
    # in that case so channels 70-71 stay zero (cleaner input).
    if not drop_rmap:
        mapping_ch0 = np.where(response_map == 0, 1.0, 0.0)  # std = [1,0]
        mapping_ch1 = np.where(response_map == 0, 0.0, 1.0)  # rev = [0,1]
        trial.add('input', mapping_idx[0], ons=meta_on, offs=cue_offs, strengths=mapping_ch0)
        trial.add('input', mapping_idx[1], ons=meta_on, offs=cue_offs, strengths=mapping_ch1)

    # ---- Stimulus generation (Stage 2.5 fix: symmetric signs to remove modality shortcut) ----
    # ORIGINAL hierarchical task used gamma_bar_aud ∈ [-0.9,-1.1], gamma_bar_vis ∈ [+0.9,+1.1].
    # That sign asymmetry let the readout solve "which modality" from stim sign alone, ignoring
    # the cue, and produced an "always-auditory" collapse on Stage-2 smoke. Compositional task
    # uses MATCHED positive ranges so the model must use the modality cue to route.
    gamma_bar_vis = rng.uniform(0.9, 1.1, batch_size)
    gamma_bar_aud = rng.uniform(0.9, 1.1, batch_size)  # was [-0.9,-1.1] in hierarchical
    c_vis = rng.choice([-0.2, 0.2], (batch_size,))
    c_aud = rng.choice([-0.2, 0.2], (batch_size,))
    mean_vis_0 = gamma_bar_vis + c_vis
    mean_vis_1 = gamma_bar_vis - c_vis
    mean_aud_0 = gamma_bar_aud + c_aud
    mean_aud_1 = gamma_bar_aud - c_aud
    stim_std = config.get('stim_std', 0.1)
    vis_modality_stim_0 = rng.normal(loc=mean_vis_0, scale=stim_std, size=batch_size)
    vis_modality_stim_1 = rng.normal(loc=mean_vis_1, scale=stim_std, size=batch_size)
    aud_modality_stim_0 = rng.normal(loc=mean_aud_0, scale=stim_std, size=batch_size)
    aud_modality_stim_1 = rng.normal(loc=mean_aud_1, scale=stim_std, size=batch_size)

    # Stimulus on named stim_idx (NOT bare -6,-5,-4,-3 — those would clobber mapping/polarity)
    trial.add('input', stim_idx[0], ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_0)
    trial.add('input', stim_idx[1], ons=stim1_on, offs=stim1_off, strengths=vis_modality_stim_1)
    trial.add('input', stim_idx[2], ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_0)
    trial.add('input', stim_idx[3], ons=stim1_on, offs=stim1_off, strengths=aud_modality_stim_1)

    # ---- Modality cue (ring/pair active per wrapper). c_cue is always positive
    # because modality is fixed by wrapper here — sign carries no info. ----
    cue_uncertainty = config.get('cue_uncertainty', 1.0)
    p_coh = np.atleast_1d(rng.choice([config['p_coh']]))[0]

    if lower_context == 'RDM':
        scale_RDM = config['scale_RDM']
        c_cue = np.full(batch_size, 1.0 * scale_RDM) * cue_uncertainty
        cue_dim = n_ring_RDM
        # OPT-IN cue mass-normalization (compositional_rdm_cue_norm flag).
        # The 64-channel RDM cue produces ~32x more aggregate input than the 2-channel HL cue.
        # All RDM channels carry the SAME c_cue value (fully correlated), so the total drive
        # scales LINEARLY with cue_dim, not sqrt(cue_dim) (which would assume iid channels).
        # Default OFF preserves existing behavior. When ON, divide per-channel strength by
        # cue_dim/n_ring_HL so total cue energy matches HL exactly.
        if config.get('compositional_rdm_cue_norm', False):
            n_ring_HL = config.get('n_ring_HL', 2)
            norm_factor = float(max(1, cue_dim) / max(1, n_ring_HL))  # LINEAR: total drive match
            c_cue = c_cue / norm_factor
        # Modality cue write window: lower_off normally, response_off if scaffold_modality
        modality_cue_offs = response_off if scaffold_modality else lower_off
        for i in range(int(cue_dim * p_coh)):
            trial.add('input', i, ons=lower_on, offs=modality_cue_offs, strengths=c_cue)
        # Inline RDM noise + per-timestep channel shuffle (copied from hierarchical)
        # Shuffle ALWAYS operates on lower window only (frames 12..42). When
        # scaffold_modality=True, the extension frames (42..response_off) carry
        # constant c_cue (no shuffle, no noise) — preserved by the carry-over below.
        shuffle_matrix = []
        for _ in range(lower_duration):
            num = np.arange(cue_dim)
            rng.shuffle(num)  # Bug #15 fix: use seeded rng, not global
            shuffle_matrix.append(num)
        x_temp = np.zeros(shape=trial.x.shape, dtype=np.float32)
        num_noise_ch = n_ring_RDM - int(n_ring_RDM * p_coh)
        if num_noise_ch > 0:
            lo0 = int(lower_on[0])
            lo_end = int(lower_off[0])
            noise = rng.uniform(
                -config.get('scale_random', 0.1) * scale_RDM,
                config.get('scale_random', 0.1) * scale_RDM,
                trial.x[lo0:lo_end, :, int(cue_dim * p_coh):n_ring_RDM].shape,
            )
            trial.x[lo0:lo_end, :, int(cue_dim * p_coh):n_ring_RDM] = noise
        # Per-timestep shuffle of RDM channels (lower window only)
        # Carry over EVERYTHING from trial.x except the lower window — this preserves
        # the scaffold_modality extension frames (42..response_off) on RDM channels.
        for batch_idx in range(batch_size):
            lo0 = int(lower_on[batch_idx])
            lo_end = int(lower_off[batch_idx])
            x_temp[:, batch_idx, :] = trial.x[:, batch_idx, :]   # carry over ALL channels + frames
            x_temp_1 = [trial.x[i_col, batch_idx, shuffle_matrix[i_col - lo0]]
                        for i_col in range(lo0, lo_end)]
            x_temp[lo0:lo_end, batch_idx, 0:n_ring_RDM] = x_temp_1   # overwrite lower-window RDM with shuffled
        trial.x = x_temp
        sparsity = config.get('sparsity_RDM', 0.0)
        if sparsity > 0:
            for batch_idx in range(batch_size):
                lo0 = int(lower_on[batch_idx])
                lo_end = int(lower_off[batch_idx])
                idxs = np.arange(lo0, lo_end)
                rng.shuffle(idxs)  # Bug #15 fix: use seeded rng, not global
                num_zero = int(sparsity * (lo_end - lo0))
                trial.x[idxs[:num_zero], batch_idx, 0:n_ring_RDM] = 0
    elif lower_context == 'HL':
        scale_HL = config['scale_HL']
        c_cue = np.full(batch_size, 1.0 * scale_HL) * cue_uncertainty
        num_zero = int(lower_duration * config.get('sparsity_HL', 0.0))
        num_nonzero = lower_duration - num_zero
        HL_sequences = []
        for i in range(batch_size):
            HL_seq_h = c_cue[i] * np.ones(int(p_coh * num_nonzero))
            HL_seq_l = -c_cue[i] * np.ones(num_nonzero - int(p_coh * num_nonzero))
            HL_seq_zero = np.zeros(num_zero)
            HL_seq = np.concatenate((HL_seq_h, HL_seq_l, HL_seq_zero))
            rng.shuffle(HL_seq)  # Bug #15 fix: use seeded rng, not global
            HL_sequences.append(HL_seq)
        HL_sequences = np.array(HL_sequences)
        for ch in range(hl_range[0], hl_range[1]):
            trial.add('input', ch, ons=lower_on, offs=lower_off, strengths=HL_sequences)
        # Stage 2.5C-modality: extend HL cue with constant +c_cue through response_off
        # so modality info stays available during stim and response (no WM demand).
        if scaffold_modality:
            for ch in range(hl_range[0], hl_range[1]):
                trial.add('input', ch, ons=lower_off, offs=response_off, strengths=c_cue)
    else:
        raise ValueError(f"COMPOSITIONAL: unknown lower_context: {lower_context}")

    # ---- Target computation: 3-step compositional pipeline ----
    # Raw direction within each modality (independent of factor levels).
    # With matched positive gamma_bars (Stage 2.5 fix), aud comparison is direct (no abs needed).
    raw_vis_high = (mean_vis_0 > mean_vis_1)
    raw_aud_high = (mean_aud_0 > mean_aud_1)
    raw_high = np.where(modality == 0, raw_vis_high, raw_aud_high)

    def compose_target(mod_arr, pol_arr, rmap_arr, vis_high, aud_high):
        rh = np.where(mod_arr == 0, vis_high, aud_high)
        polarity_applied = np.where(pol_arr == 0, rh, ~rh)
        final_high = np.where(rmap_arr == 0, polarity_applied, ~polarity_applied)
        # Class encoding: vis_high=1, vis_low=2, aud_high=3, aud_low=4
        return np.where(mod_arr == 0,
                        np.where(final_high, 1, 2),
                        np.where(final_high, 3, 4))

    modality_arr = np.full(batch_size, modality, dtype=int)
    # Per-trial XOR mask. With curriculum: xor_p ramps from 0 (no XOR, target=raw_dir)
    # to 1 (full XOR, target=polarity XOR raw_dir) over warmup epochs. With explicit
    # no_polarity_inversion flag: xor_p forced to 0. Default xor_p=1.0 (full XOR).
    xor_mask = rng.random(batch_size) < xor_p   # bool array
    polarity_for_target = np.where(xor_mask, polarity, np.zeros_like(polarity))
    target_choice = compose_target(modality_arr, polarity_for_target, response_map,
                                   raw_vis_high, raw_aud_high)

    # ---- Output target one-hot + cost mask ----
    output_target0 = (target_choice == 1).astype(float)
    output_target1 = (target_choice == 2).astype(float)
    output_target2 = (target_choice == 3).astype(float)
    output_target3 = (target_choice == 4).astype(float)
    n_out = config.get('n_output', 4)
    for ch in range(n_out):
        trial.add('out', ch, ons=response_on, offs=response_off,
                  strengths=[output_target0, output_target1,
                             output_target2, output_target3][ch])
    mask_ons_map = {'cueOn': lower_on, 'delayOn': lower_off,
                    'stimOn': stim1_on, 'respOn': response_on}
    mask_on = mask_ons_map.get(config.get('mask_start', 'respOn'), response_on)
    for ch in range(n_out):
        trial.add('cost_mask', ch, ons=mask_on, offs=response_off, strengths=trial.expand(1.))

    # ---- Counterfactual targets for error taxonomy (Stage 2+) ----
    flipped_modality = 1 - modality_arr
    flipped_polarity = 1 - polarity
    flipped_rmap = 1 - response_map
    wrong_modality_choice = compose_target(flipped_modality, polarity, response_map,
                                           raw_vis_high, raw_aud_high)
    wrong_polarity_choice = compose_target(modality_arr, flipped_polarity, response_map,
                                           raw_vis_high, raw_aud_high)
    wrong_mapping_choice = compose_target(modality_arr, polarity, flipped_rmap,
                                          raw_vis_high, raw_aud_high)
    # wrong_ctx_choice keeps the existing 4AFC error-taxonomy contract
    # (the answer if the wrong modality were selected)
    wrong_ctx_choice = wrong_modality_choice

    # ---- Epochs dict (cue_stimulus is required by generate_trials) ----
    trial.epochs = {
        'fix': (None, meta_on),
        'meta_cue': (meta_on, lower_off),
        'cue_stimulus': (lower_on, lower_off),
        'stimulus': (stim1_on, stim1_off),
        'response': (response_on, response_off),
    }

    # ---- Trial metadata (factor fields + standard 4AFC fields) ----
    trial.p_coh = p_coh
    trial.strength_cue = c_cue
    trial.target_choice = target_choice
    trial.wrong_ctx_choice = wrong_ctx_choice
    trial.wrong_modality_choice = wrong_modality_choice
    trial.wrong_polarity_choice = wrong_polarity_choice
    trial.wrong_mapping_choice = wrong_mapping_choice
    trial.modality = modality_arr
    trial.polarity = polarity
    trial.response_map = response_map
    trial.combo_id = combo_id
    trial.is_heldout = is_heldout
    trial.lower_context_name = lower_context
    trial.mean_vis_0 = mean_vis_0
    trial.mean_vis_1 = mean_vis_1
    trial.mean_aud_0 = mean_aud_0
    trial.mean_aud_1 = mean_aud_1
    trial.raw_vis_high = raw_vis_high
    trial.raw_aud_high = raw_aud_high
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    # ---- Final assertion: all factor fields populated, no NaN ----
    for fld in ('modality', 'polarity', 'response_map', 'combo_id', 'is_heldout',
                'target_choice', 'wrong_modality_choice',
                'wrong_polarity_choice', 'wrong_mapping_choice'):
        v = getattr(trial, fld)
        assert v.shape == (batch_size,), f"COMPOSITIONAL: {fld} shape {v.shape} != ({batch_size},)"
        assert not np.any(np.isnan(v.astype(float))), f"COMPOSITIONAL: {fld} contains NaN"

    if _compositional_first_call:
        combo_dist = np.bincount(combo_id, minlength=8).tolist()
        modality_dist = np.bincount(modality_arr, minlength=2).tolist()
        polarity_dist = np.bincount(polarity, minlength=2).tolist()
        rmap_dist = np.bincount(response_map, minlength=2).tolist()
        target_dist = np.bincount(target_choice, minlength=5)[1:].tolist()  # classes 1..4
        print(f"\n[COMPOSITIONAL 4AFC] modality={modality} ({lower_context}) | mode={mode}")
        print(f"  Indices: rdm={rdm_range} hl={hl_range} stim={stim_idx} "
              f"mapping={mapping_idx} polarity={polarity_idx} | n_input={n_input}")
        print(f"  Stage 2.5C flags: drop_rmap={drop_rmap} scaffold(pol/map)={scaffold} "
              f"scaffold_modality={scaffold_modality} no_heldout={no_heldout} "
              f"no_polarity_inversion={no_polarity_inversion}")
        print(f"  Polarity/mapping cue ON: frames {int(meta_on[0])}..{int(cue_offs[0])} "
              f"({'ON through response' if scaffold else 'OFF after lower'})")
        print(f"  Modality cue ON: frames {int(lower_on[0])}..{int(response_off[0]) if scaffold_modality else int(lower_off[0])} "
              f"({'ON through response (constant in extension)' if scaffold_modality else 'OFF after lower'})")
        print(f"  Combo dist (id 0..7): {combo_dist} | heldout n={int(is_heldout.sum())}")
        print(f"  Factor counts: modality (vis/aud)={modality_dist}, polarity (pro/anti)={polarity_dist}, "
              f"response_map (std/rev)={rmap_dist}")
        print(f"  Target class counts (1..4): {target_dist}  [chance per class = {batch_size/4:.1f}]")
        _compositional_first_call = False

    return trial


def COMPOSITIONAL_RDM_task(config, mode, **kwargs):
    kwargs['lower_context'] = 'RDM'
    return _COMPOSITIONAL_4AFC_task(config, mode, **kwargs)


def COMPOSITIONAL_HL_task(config, mode, **kwargs):
    kwargs['lower_context'] = 'HL'
    return _COMPOSITIONAL_4AFC_task(config, mode, **kwargs)


# =============================================================================
# FACTORIZED 2-CHOICE TASK (May 16 2026, post-spine-pivot)
# Sequential factor cues: Cue A (modality) -> delay -> Cue B (polarity) ->
# integration -> bivariate stim -> response. Shared 2-choice readout.
# SCAN-style heldout: train 3 of 4 (mod x pol) combinations, test the 4th.
#
# Input layout REUSES _compositional_resolve_indices (n_input = n_ring_RDM +
# n_ring_HL + 4 + 2 + 2 = 74). mapping_idx is unused. The same model can
# train on either compositional 4AFC or factorized 2-choice.
#
# Trial timing (xtdim = 87 frames @ dt=20ms = 1740ms):
#   fix         0-2     fixation
#   cue_a       2-22    modality cue ON (RDM ring or HL pair)
#   delay_a     22-37   WM gap (cue A must be held)
#   cue_b       37-57   polarity cue ON (pro/anti pair)
#   integration 57-72   no cues, no stim (the spike-jitter target window)
#   stimulus    72-82   bivariate vis+aud evidence streams
#   response    82-87   choice 1 vs choice 2 readout
#
# Choice rule (simple, conceptually transparent):
#   1. Modality cue picks the attended stream (visual or auditory).
#   2. raw_high = (attended stream's mean_0 > attended stream's mean_1).
#   3. pro = identity, anti = swap: target = raw_high XOR (polarity==anti).
#   4. target -> 1 if true, 2 if false.
# =============================================================================
_factorized_first_call = True

# Heldout combo (mod, pol). Default (1, 1) = (aud, anti). Configurable via
# config['factorized_heldout_combo']. Use config['factorized_no_heldout']=True
# for Stage-1 full-factorial sanity training.
_FACTORIZED_HELDOUT = (1, 1)


def _FACTORIZED_2CHOICE_task(config, mode, **kwargs):
    """Shared 2-choice factorized routing task with SEQUENTIAL cues.

    See header comment above for full spec. Wrapper sets lower_context to
    'RDM' (modality=visual) or 'HL' (modality=auditory). Polarity is sampled
    per trial subject to the heldout split.
    """
    global _factorized_first_call
    dt = config['dt']
    rng = config['rng']
    batch_size = kwargs['batch_size']
    lower_context = kwargs['lower_context']
    modality = 0 if lower_context == 'RDM' else 1

    n_input = config['n_input']
    n_ring_RDM = config['n_ring_RDM']
    n_ring_HL = config['n_ring_HL']
    rdm_range, hl_range, stim_idx, mapping_idx, polarity_idx = (
        _compositional_resolve_indices(n_input, n_ring_RDM, n_ring_HL)
    )

    # 3-factor mode: add response_map (std/rev) as a third factor. 2x2x2=8 combos.
    # heldout combo becomes (modality, polarity, rmap). Default (1,1,1) = (aud, anti, rev).
    three_factor = bool(config.get('factorized_3factor', False))

    # Heldout-combo sampling
    no_heldout = bool(config.get('factorized_no_heldout', False))
    _hc = config.get('factorized_heldout_combo', None)
    if three_factor:
        if _hc is None:
            h_mod, h_pol, h_rmap = (1, 1, 1)  # (aud, anti, rev)
        else:
            h_mod, h_pol, h_rmap = _hc[0], _hc[1], _hc[2] if len(_hc) >= 3 else 1
    else:
        if _hc is None:
            h_mod, h_pol = _FACTORIZED_HELDOUT
        else:
            h_mod, h_pol = _hc[0], _hc[1]
        h_rmap = 0  # unused

    if mode == 'test_heldout':
        if no_heldout:
            raise ValueError("FACTORIZED: test_heldout incompatible with factorized_no_heldout=True")
        if modality != h_mod:
            raise ValueError(
                f"FACTORIZED: test_heldout requires modality={h_mod} "
                f"(call the matching wrapper); got modality={modality}.")
        polarity = np.full(batch_size, h_pol, dtype=int)
        rmap = np.full(batch_size, h_rmap, dtype=int)
    else:
        # 'random', 'random_validate', 'test_train_combos' sample from valid combos.
        if three_factor:
            all_combos = [(p, r) for p in (0, 1) for r in (0, 1)]
            if no_heldout or modality != h_mod:
                valid = all_combos
            else:
                valid = [(p, r) for (p, r) in all_combos if (p, r) != (h_pol, h_rmap)]
            idx = rng.choice(len(valid), batch_size)
            polarity = np.array([valid[i][0] for i in idx], dtype=int)
            rmap = np.array([valid[i][1] for i in idx], dtype=int)
        else:
            if no_heldout or modality != h_mod:
                valid_pols = [0, 1]
            else:
                valid_pols = [p for p in (0, 1) if p != h_pol]
            idx = rng.choice(len(valid_pols), batch_size)
            polarity = np.array([valid_pols[i] for i in idx], dtype=int)
            rmap = np.zeros(batch_size, dtype=int)

    if three_factor:
        combo_id = (4 * modality + 2 * polarity + rmap).astype(int)
        if no_heldout:
            is_heldout = np.zeros(batch_size, dtype=int)
        else:
            is_heldout = ((modality == h_mod) & (polarity == h_pol) & (rmap == h_rmap)).astype(int)
    else:
        combo_id = (2 * modality + polarity).astype(int)
        if no_heldout:
            is_heldout = np.zeros(batch_size, dtype=int)
        else:
            is_heldout = ((modality == h_mod) & (polarity == h_pol)).astype(int)

    # Hard assertions on combo split
    if mode in ('random', 'random_validate'):
        assert is_heldout.sum() == 0, (
            f"FACTORIZED: heldout combo leaked into training mode={mode} "
            f"({int(is_heldout.sum())}/{batch_size} trials)")
    elif mode == 'test_heldout':
        assert is_heldout.sum() == batch_size, (
            f"FACTORIZED: test_heldout produced {int(is_heldout.sum())}/{batch_size}")
    elif mode == 'test_train_combos':
        assert is_heldout.sum() == 0, (
            f"FACTORIZED: test_train_combos leaked heldout "
            f"({int(is_heldout.sum())}/{batch_size})")

    # Sequential timing (frame indices for dt=20ms; default xtdim=87).
    # The integration window (between cue_b_off and stim_on) is the maintenance
    # demand. Default 300ms = 15 frames. Configurable via config['factorized_maintenance_ms']
    # for shortened-maintenance Stage 0 pilots (e.g., 100ms = 5 frames, 200ms = 10 frames).
    f = lambda ms: int(ms / dt)
    cue_a_on  = np.full(batch_size, f(40),   dtype=int)   # frame 2
    cue_a_off = np.full(batch_size, f(440),  dtype=int)   # frame 22
    delay_a_off = np.full(batch_size, f(740), dtype=int)  # frame 37
    cue_b_on  = delay_a_off
    cue_b_off = np.full(batch_size, f(1140), dtype=int)   # frame 57
    _maint_ms = int(config.get('factorized_maintenance_ms', 300))
    integ_off = np.full(batch_size, f(1140 + _maint_ms), dtype=int)
    stim_on   = integ_off
    stim_off  = np.full(batch_size, f(1140 + _maint_ms + 200), dtype=int)
    response_on  = stim_off
    response_off = np.full(batch_size, f(1140 + _maint_ms + 200 + 100), dtype=int)
    xtdim = response_off
    trial = Trial(config, xtdim.max(), batch_size)

    # Scaffold flag: when factorized_scaffold=True, both cues stay ON through the
    # stimulus window (off at response_on). This removes the WM demand and lets the
    # model use the cues at stim time directly. Off by default (sequential task).
    factorized_scaffold = bool(config.get('factorized_scaffold', False))
    cue_a_real_off = stim_off if factorized_scaffold else cue_a_off
    cue_b_real_off = stim_off if factorized_scaffold else cue_b_off

    # Cue A: modality cue (constant; no shuffle, no noise).
    # Visual modality uses RDM ring; auditory modality uses HL pair. Same
    # channels as the existing compositional task so the input layout is shared.
    cue_uncertainty = config.get('cue_uncertainty', 1.0)
    if lower_context == 'RDM':
        scale_RDM = config['scale_RDM']
        c_cue = np.full(batch_size, 1.0 * scale_RDM) * cue_uncertainty
        # Apply optional mass-normalization so RDM and HL drives match (carry-over from compositional).
        if config.get('compositional_rdm_cue_norm', False):
            norm_factor = float(max(1, n_ring_RDM) / max(1, n_ring_HL))
            c_cue = c_cue / norm_factor
        for ch in range(rdm_range[0], rdm_range[1]):
            trial.add('input', ch, ons=cue_a_on, offs=cue_a_real_off, strengths=c_cue)
    elif lower_context == 'HL':
        scale_HL = config['scale_HL']
        c_cue = np.full(batch_size, 1.0 * scale_HL) * cue_uncertainty
        for ch in range(hl_range[0], hl_range[1]):
            trial.add('input', ch, ons=cue_a_on, offs=cue_a_real_off, strengths=c_cue)
    else:
        raise ValueError(f"FACTORIZED: unknown lower_context: {lower_context}")

    # Cue B: polarity cue (2 one-hot channels) active during cue_b window only.
    polarity_ch0 = np.where(polarity == 0, 1.0, 0.0)  # pro  = [1, 0]
    polarity_ch1 = np.where(polarity == 0, 0.0, 1.0)  # anti = [0, 1]
    trial.add('input', polarity_idx[0], ons=cue_b_on, offs=cue_b_real_off, strengths=polarity_ch0)
    trial.add('input', polarity_idx[1], ons=cue_b_on, offs=cue_b_real_off, strengths=polarity_ch1)
    # Mapping cue (3-factor only): rmap=std vs rev, 2 one-hot channels, same cue_b window.
    if three_factor:
        mapping_ch0 = np.where(rmap == 0, 1.0, 0.0)  # std = [1, 0]
        mapping_ch1 = np.where(rmap == 0, 0.0, 1.0)  # rev = [0, 1]
        trial.add('input', mapping_idx[0], ons=cue_b_on, offs=cue_b_real_off, strengths=mapping_ch0)
        trial.add('input', mapping_idx[1], ons=cue_b_on, offs=cue_b_real_off, strengths=mapping_ch1)
    # else mapping_idx unused: leave channels at zero (no write).

    # Bivariate stimulus (vis stream + aud stream). Symmetric ranges so the
    # readout cannot infer modality from stim sign alone (Stage 2.5 fix carried over).
    gamma_bar_vis = rng.uniform(0.9, 1.1, batch_size)
    gamma_bar_aud = rng.uniform(0.9, 1.1, batch_size)
    c_vis = rng.choice([-0.2, 0.2], (batch_size,))
    c_aud = rng.choice([-0.2, 0.2], (batch_size,))
    mean_vis_0 = gamma_bar_vis + c_vis
    mean_vis_1 = gamma_bar_vis - c_vis
    mean_aud_0 = gamma_bar_aud + c_aud
    mean_aud_1 = gamma_bar_aud - c_aud
    stim_std = config.get('stim_std', 0.1)
    vis_stim_0 = rng.normal(loc=mean_vis_0, scale=stim_std, size=batch_size)
    vis_stim_1 = rng.normal(loc=mean_vis_1, scale=stim_std, size=batch_size)
    aud_stim_0 = rng.normal(loc=mean_aud_0, scale=stim_std, size=batch_size)
    aud_stim_1 = rng.normal(loc=mean_aud_1, scale=stim_std, size=batch_size)
    trial.add('input', stim_idx[0], ons=stim_on, offs=stim_off, strengths=vis_stim_0)
    trial.add('input', stim_idx[1], ons=stim_on, offs=stim_off, strengths=vis_stim_1)
    trial.add('input', stim_idx[2], ons=stim_on, offs=stim_off, strengths=aud_stim_0)
    trial.add('input', stim_idx[3], ons=stim_on, offs=stim_off, strengths=aud_stim_1)

    # Target: 2-class. Modality picks raw_high; polarity flips or keeps; rmap (3-factor) flips again.
    raw_vis_high = (mean_vis_0 > mean_vis_1)
    raw_aud_high = (mean_aud_0 > mean_aud_1)
    raw_high = np.where(modality == 0, raw_vis_high, raw_aud_high)
    polarity_applied = np.where(polarity == 0, raw_high, ~raw_high)
    if three_factor:
        final_high = np.where(rmap == 0, polarity_applied, ~polarity_applied)
    else:
        final_high = polarity_applied
    target_choice = np.where(final_high, 1, 2).astype(int)  # class 1 or 2

    # Output one-hot (n_output must be 2)
    n_out = config.get('n_output', 2)
    assert n_out == 2, (
        f"FACTORIZED: expects n_output=2, got {n_out}. "
        "Set hp['n_output']=2 in the mode function.")
    output_target0 = (target_choice == 1).astype(float)
    output_target1 = (target_choice == 2).astype(float)
    trial.add('out', 0, ons=response_on, offs=response_off, strengths=output_target0)
    trial.add('out', 1, ons=response_on, offs=response_off, strengths=output_target1)

    # Cost mask (response window only)
    trial.add('cost_mask', 0, ons=response_on, offs=response_off, strengths=trial.expand(1.))
    trial.add('cost_mask', 1, ons=response_on, offs=response_off, strengths=trial.expand(1.))

    # Counterfactual targets for error taxonomy
    flipped_modality_arr = np.full(batch_size, 1 - modality, dtype=int)
    flipped_polarity = 1 - polarity
    raw_high_flipped_mod = np.where(flipped_modality_arr == 0, raw_vis_high, raw_aud_high)
    polarity_applied_fm = np.where(polarity == 0, raw_high_flipped_mod, ~raw_high_flipped_mod)
    wrong_modality_choice = np.where(polarity_applied_fm, 1, 2).astype(int)
    polarity_applied_fp = np.where(flipped_polarity == 0, raw_high, ~raw_high)
    wrong_polarity_choice = np.where(polarity_applied_fp, 1, 2).astype(int)

    trial.epochs = {
        'fix': (None, cue_a_on),
        'cue_a': (cue_a_on, cue_a_off),
        'delay_a': (cue_a_off, delay_a_off),
        'cue_b': (cue_b_on, cue_b_off),
        'integration': (cue_b_off, integ_off),
        'stimulus': (stim_on, stim_off),
        'response': (response_on, response_off),
        'cue_stimulus': (cue_a_on, cue_a_off),  # alias for backward-compat
    }

    trial.p_coh = float(np.atleast_1d(rng.choice([config['p_coh']]))[0])
    trial.strength_cue = c_cue
    trial.target_choice = target_choice
    trial.wrong_modality_choice = wrong_modality_choice
    trial.wrong_polarity_choice = wrong_polarity_choice
    trial.wrong_ctx_choice = wrong_modality_choice  # backward-compat alias
    trial.modality = np.full(batch_size, modality, dtype=int)
    trial.polarity = polarity
    trial.response_map = rmap
    trial.combo_id = combo_id
    trial.is_heldout = is_heldout
    trial.lower_context_name = lower_context
    trial.mean_vis_0 = mean_vis_0
    trial.mean_vis_1 = mean_vis_1
    trial.mean_aud_0 = mean_aud_0
    trial.mean_aud_1 = mean_aud_1
    trial.raw_vis_high = raw_vis_high
    trial.raw_aud_high = raw_aud_high
    trial.seq_len = xtdim
    trial.max_seq_len = xtdim.max()

    for fld in ('modality', 'polarity', 'response_map', 'combo_id', 'is_heldout',
                'target_choice', 'wrong_modality_choice', 'wrong_polarity_choice'):
        v = getattr(trial, fld)
        assert v.shape == (batch_size,), f"FACTORIZED: {fld} shape {v.shape} != ({batch_size},)"
        assert not np.any(np.isnan(v.astype(float))), f"FACTORIZED: {fld} contains NaN"

    if _factorized_first_call:
        max_combos = 8 if three_factor else 4
        combo_dist = np.bincount(combo_id, minlength=max_combos).tolist()
        polarity_dist = np.bincount(polarity, minlength=2).tolist()
        rmap_dist = np.bincount(rmap, minlength=2).tolist() if three_factor else [batch_size, 0]
        target_dist = np.bincount(target_choice, minlength=3)[1:].tolist()
        nf_tag = "3-FACTOR" if three_factor else "2-FACTOR"
        print(f"\n[FACTORIZED {nf_tag} 2CHOICE] modality={modality} ({lower_context}) | mode={mode}")
        print(f"  Layout: cue_a {int(cue_a_on[0])}..{int(cue_a_off[0])}, "
              f"delay_a {int(cue_a_off[0])}..{int(delay_a_off[0])}, "
              f"cue_b {int(cue_b_on[0])}..{int(cue_b_off[0])}, "
              f"integration {int(cue_b_off[0])}..{int(integ_off[0])}, "
              f"stim {int(stim_on[0])}..{int(stim_off[0])}, "
              f"resp {int(response_on[0])}..{int(response_off[0])}")
        _map_tag = "used" if three_factor else "unused"
        print(f"  Indices: rdm={rdm_range} hl={hl_range} stim={stim_idx} "
              f"polarity={polarity_idx} | n_input={n_input} | mapping_idx={mapping_idx} ({_map_tag})")
        if three_factor:
            print(f"  Heldout: combo=({h_mod},{h_pol},{h_rmap}) no_heldout={no_heldout} | "
                  f"is_heldout n={int(is_heldout.sum())}/{batch_size}")
            print(f"  Combo dist (id 0..7): {combo_dist} | polarity={polarity_dist} | rmap (std/rev)={rmap_dist}")
        else:
            print(f"  Heldout: combo=({h_mod},{h_pol}) no_heldout={no_heldout} | "
                  f"is_heldout n={int(is_heldout.sum())}/{batch_size}")
            print(f"  Combo dist (id 0..3): {combo_dist} | polarity={polarity_dist}")
        print(f"  Target class counts (1,2): {target_dist} [chance per class = {batch_size/2:.1f}]")
        _factorized_first_call = False

    return trial


def FACTORIZED_RDM_task(config, mode, **kwargs):
    kwargs['lower_context'] = 'RDM'
    return _FACTORIZED_2CHOICE_task(config, mode, **kwargs)


def FACTORIZED_HL_task(config, mode, **kwargs):
    kwargs['lower_context'] = 'HL'
    return _FACTORIZED_2CHOICE_task(config, mode, **kwargs)


# =============================================================================
# OPERATOR TRANSFER TASK (Jun 3 2026, Step 2 of CMOB rescue plan)
#
# Visual-only delayed operator-transfer task with primitive-factor structure.
# Tests whether MD-PFC can maintain a learned operator across a cue-off delay
# and APPLY it to held-out content (op, content) combinations.
#
# Input layout (n_input = 8):
#   ch 0..3 : operator one-hot (identity / invert / rotate+1 / rotate-1)
#   ch 4..7 : content one-hot bin (0 / 1 / 2 / 3)
#
# Output layout (n_output = 4): one-hot over transformed content bin
#
# Trial timing (delay configurable via config['operator_maintenance_ms']):
#   fix:        0      -> 2          (40 ms)
#   op_cue:     2      -> 22         (400 ms, operator one-hot ON)
#   delay:      22     -> 22+M       (M = maintenance_ms/dt frames)
#   stim:       22+M   -> 22+M+10    (200 ms, content one-hot ON)
#   response:   stim_off -> stim_off+5  (100 ms)
#
# Operator semantics on 4 content bins (c in {0,1,2,3}):
#   0: identity  -> out = c
#   1: invert    -> out = 3 - c
#   2: rotate+1  -> out = (c + 1) % 4
#   3: rotate-1  -> out = (c - 1) % 4
#
# Held-out cells: 2 of 16 = {(invert, c=3), (rotate+1, c=0)}.
# Override via config['operator_holdouts'] = [(op, c), ...].
# Sanity: config['operator_no_heldout'] = True trains on all 16 cells.
#
# Modes:
#   random / random_validate: trials drawn from trained (non-heldout) cells
#   test_heldout            : trials drawn from heldout cells only
# =============================================================================
_OPERATOR_TRANSFER_HOLDOUTS = ((1, 3), (2, 0))  # (invert, c=3) and (rotate+1, c=0)
_operator_transfer_first_call = True


def _apply_operator(op, c, n_bins=4):
    """Pure function: operator id (0..3) applied to content bin (0..n_bins-1)."""
    if op == 0:      # identity
        return c
    elif op == 1:    # invert
        return n_bins - 1 - c
    elif op == 2:    # rotate +1
        return (c + 1) % n_bins
    elif op == 3:    # rotate -1
        return (c - 1) % n_bins
    raise ValueError(f"OPERATOR_TRANSFER: unknown operator id {op}")


_OPERATOR_PERM_CACHE = {}


def _operator_perm_table(n_op, n_bins, seed):
    """Deterministic (n_op, n_bins) table of arbitrary permutations of the content set.

    Operator 0 is identity (interpretable anchor); operators 1..n_op-1 are distinct random
    permutations of {0..n_bins-1}. Because the operators carry NO arithmetic structure, there
    is no compressing rule: solving requires storing each operator's full lookup table, so the
    task imposes n_op x n_bins independent (operator, content)->output associations. This is the
    capacity-bound load used by the scale-necessity test. Fixed by `seed` (independent of the run
    seed) so the task is identical across network sizes, run seeds, and train/eval calls. Cached.
    """
    key = (int(n_op), int(n_bins), int(seed))
    if key in _OPERATOR_PERM_CACHE:
        return _OPERATOR_PERM_CACHE[key]
    rng = np.random.default_rng(seed)
    base = np.arange(n_bins, dtype=int)
    table = [base.copy()]                       # op 0 = identity
    seen = {tuple(base.tolist())}
    attempts = 0
    while len(table) < n_op:
        perm = rng.permutation(n_bins)
        t = tuple(perm.tolist())
        if t not in seen:                       # keep all operators distinct
            seen.add(t)
            table.append(perm)
        attempts += 1
        if attempts > 10000 * max(n_op, 1):
            raise ValueError(
                f"_operator_perm_table: cannot draw {n_op} distinct permutations of {n_bins} bins")
    table = np.stack(table).astype(int)         # (n_op, n_bins)
    _OPERATOR_PERM_CACHE[key] = table
    return table


def OPERATOR_TRANSFER_task(config, mode, **kwargs):
    """Delayed operator-transfer task. See module-level header."""
    global _operator_transfer_first_call

    dt = config['dt']
    rng = config['rng']
    n_op = int(config.get('operator_n_ops', 4))
    n_bins = int(config.get('operator_n_bins', 4))
    arbitrary = bool(config.get('operator_arbitrary_perms', False))
    perm_seed = int(config.get('operator_perm_seed', 1234))
    n_input_required = n_op + n_bins   # mode function asserts n_input >= n_op + n_bins
    n_output = n_bins
    # Capacity-bound load: each operator is a fixed random permutation of the content set
    # (no arithmetic shortcut, so WM must store n_op x n_bins associations). Default path keeps
    # the 4 named operators (identity/invert/rotate+/-1) for backward compatibility.
    perm_table = _operator_perm_table(n_op, n_bins, perm_seed) if arbitrary else None
    if not arbitrary:
        assert n_op <= 4, (
            f"OPERATOR_TRANSFER: named-operator path supports n_op<=4; got n_op={n_op}. "
            f"Use --operator_arbitrary_perms to scale beyond 4 operators.")

    # Batch size
    if 'batch_size' in kwargs:
        batch_size = int(kwargs['batch_size'])
    elif mode == 'random':
        batch_size = int(config.get('batch_size_train', 64))
    else:
        batch_size = int(config.get('batch_size_test', 64))

    # Held-out configuration
    no_heldout = bool(config.get('operator_no_heldout', False))
    holdouts = config.get('operator_holdouts', _OPERATOR_TRANSFER_HOLDOUTS)
    holdout_set = set(tuple(c) for c in holdouts)
    all_cells = [(o, c) for o in range(n_op) for c in range(n_bins)]
    trained_cells = [cell for cell in all_cells if cell not in holdout_set]
    held_cells = [cell for cell in all_cells if cell in holdout_set]

    # Cell pool selection by mode
    if no_heldout:
        cell_pool = all_cells
    elif mode == 'test_heldout':
        cell_pool = held_cells if held_cells else all_cells
    else:
        cell_pool = trained_cells

    cell_idxs = rng.choice(len(cell_pool), size=batch_size)
    operator = np.array([cell_pool[i][0] for i in cell_idxs], dtype=int)
    raw_content = np.array([cell_pool[i][1] for i in cell_idxs], dtype=int)
    if arbitrary:
        output_bin = np.array([perm_table[o, c] for o, c in zip(operator, raw_content)], dtype=int)
    else:
        output_bin = np.array([_apply_operator(o, c, n_bins) for o, c in zip(operator, raw_content)], dtype=int)
    is_heldout = np.array([1 if (int(o), int(c)) in holdout_set else 0
                           for o, c in zip(operator, raw_content)], dtype=int)

    # Hard assertions per mode
    if mode in ('random', 'random_validate') and not no_heldout:
        assert is_heldout.sum() == 0, (
            f"OPERATOR_TRANSFER {mode}: heldout leaked ({int(is_heldout.sum())}/{batch_size})")
    elif mode == 'test_heldout':
        assert is_heldout.sum() == batch_size, (
            f"OPERATOR_TRANSFER test_heldout: {int(is_heldout.sum())}/{batch_size}")

    # Frame timing
    f = lambda ms: int(ms / dt)
    fix_off = np.full(batch_size, f(40), dtype=int)             # 2
    cue_off = np.full(batch_size, f(440), dtype=int)            # 22
    _maint_ms = int(config.get('operator_maintenance_ms', 0))
    delay_off = np.full(batch_size, f(440 + _maint_ms), dtype=int)
    stim_on = delay_off
    stim_off = np.full(batch_size, f(440 + _maint_ms + 200), dtype=int)
    response_on = stim_off
    response_off = np.full(batch_size, f(440 + _maint_ms + 200 + 100), dtype=int)
    xtdim = response_off

    trial = Trial(config, xtdim.max(), batch_size)

    # Operator cue one-hot during cue window (channels 0..3)
    for op_idx in range(n_op):
        op_on = (operator == op_idx).astype(float)
        trial.add('input', op_idx, ons=fix_off, offs=cue_off, strengths=op_on)

    # Content stim one-hot during stim window (channels 4..7)
    stim_std = float(config.get('stim_std', 0.0))
    for c_idx in range(n_bins):
        c_on = (raw_content == c_idx).astype(float)
        if stim_std > 0:
            c_on = c_on + rng.normal(0.0, stim_std, size=batch_size)
        trial.add('input', n_op + c_idx, ons=stim_on, offs=stim_off, strengths=c_on)

    # Output one-hot in response window (channels 0..3 of output)
    for o_idx in range(n_bins):
        out_on = (output_bin == o_idx).astype(float)
        trial.add('out', o_idx, ons=response_on, offs=response_off, strengths=out_on)

    # Cost mask covers all 4 output channels during response window
    for o_idx in range(n_bins):
        trial.add('cost_mask', o_idx, ons=response_on, offs=response_off, strengths=trial.expand(1.))

    # Metadata
    trial.epochs = {
        'fix': (None, fix_off),
        'cue': (fix_off, cue_off),
        'cue_stimulus': (fix_off, cue_off),    # alias required by generate_trials wrapper
        'delay': (cue_off, delay_off),
        'integration': (cue_off, delay_off),   # alias for backward-compat
        'stimulus': (stim_on, stim_off),
        'response': (response_on, response_off),
    }
    trial.operator = operator
    trial.raw_content = raw_content
    trial.output_bin = output_bin
    trial.is_heldout = is_heldout
    trial.target_choice = (output_bin + 1).astype(int)  # 1-indexed for backward compat
    trial.seq_len = xtdim
    trial.max_seq_len = int(xtdim.max())
    # Backward-compat fields consumed by various downstream code paths (printers,
    # diagnostics, eval routines). Most are not semantically meaningful for the
    # operator-transfer task but must be present to avoid AttributeError.
    trial.p_coh = float(config.get('p_coh', 0.92))
    trial.strength_cue = np.ones(batch_size, dtype=float)
    trial.modality = np.zeros(batch_size, dtype=int)        # visual-only
    trial.polarity = operator                                # alias for compositional-eval consumers
    trial.response_map = np.zeros(batch_size, dtype=int)
    trial.combo_id = (operator * n_bins + raw_content).astype(int)  # 0..15
    trial.lower_context_name = 'OPERATOR_TRANSFER'
    trial.raw_vis_high = (raw_content >= n_bins // 2).astype(int)   # placeholder
    trial.raw_aud_high = trial.raw_vis_high
    trial.mean_vis_0 = np.zeros(batch_size, dtype=float)
    trial.mean_vis_1 = np.zeros(batch_size, dtype=float)
    trial.mean_aud_0 = np.zeros(batch_size, dtype=float)
    trial.mean_aud_1 = np.zeros(batch_size, dtype=float)
    trial.wrong_modality_choice = trial.target_choice.copy()
    trial.wrong_polarity_choice = trial.target_choice.copy()
    trial.wrong_ctx_choice = trial.target_choice.copy()

    if _operator_transfer_first_call:
        op_dist = np.bincount(operator, minlength=n_op).tolist()
        cont_dist = np.bincount(raw_content, minlength=n_bins).tolist()
        out_dist = np.bincount(output_bin, minlength=n_bins).tolist()
        print(f"\n[OPERATOR TRANSFER] mode={mode} n_input_required={n_input_required} n_output={n_output}")
        print(f"  Ch layout: op_cue 0..{n_op-1}  content_stim {n_op}..{n_op+n_bins-1}")
        print(f"  Frames: fix 0..{int(fix_off[0])}  cue {int(fix_off[0])}..{int(cue_off[0])}  "
              f"delay {int(cue_off[0])}..{int(delay_off[0])} ({_maint_ms}ms)  "
              f"stim {int(stim_on[0])}..{int(stim_off[0])}  resp {int(response_on[0])}..{int(response_off[0])}")
        print(f"  Holdouts: {sorted(holdout_set)}  trained={len(trained_cells)}  held={len(held_cells)}  "
              f"no_heldout={no_heldout}")
        print(f"  Distributions: op={op_dist}  content={cont_dist}  output={out_dist}  "
              f"heldout={int(is_heldout.sum())}/{batch_size}")
        if arbitrary:
            print(f"  Operators: {n_op} ARBITRARY fixed permutations of {n_bins} content bins "
                  f"(perm_seed={perm_seed}); op0=identity. Conjunctive load = {n_op * n_bins} associations.")
            print(f"  Perm table (rows=operator, cols=content -> output):\n{perm_table}")
        else:
            print(f"  Operator semantics: 0=identity, 1=invert(3-c), 2=rotate+1, 3=rotate-1")
        _operator_transfer_first_call = False

    return trial


rule_mapping = {
    'RDM_task': RDM_task,
    'HL_task': HL_task,
    'BIND_task': BIND_task,
    'SC_BIND_task': SC_BIND_task,
    'BIND_PROBE_task': BIND_PROBE_task,
    'COB_task': COB_task,
    'PST_task': PST_task,
    'LSEL_PROANTI_task': LSEL_PROANTI_task,
    'LSEL_TEMPORAL_task': LSEL_TEMPORAL_task,
    'SEQ_WM_task': SEQ_WM_task,
    'HYPO_task': HYPO_task,
    'VOLATILE_4AFC_task': VOLATILE_4AFC_task,
    'HIERARCHICAL_RDM_task': HIERARCHICAL_RDM_task,
    'HIERARCHICAL_HL_task': HIERARCHICAL_HL_task,
    'COMPOSITIONAL_RDM_task': COMPOSITIONAL_RDM_task,
    'COMPOSITIONAL_HL_task': COMPOSITIONAL_HL_task,
    'FACTORIZED_RDM_task': FACTORIZED_RDM_task,
    'FACTORIZED_HL_task': FACTORIZED_HL_task,
    'OPERATOR_TRANSFER_task': OPERATOR_TRANSFER_task,
               }



def generate_trials(context_name, hp, mode, noise_on=True, **kwargs):
    """Generate one batch of data.

    Args:
        hp: dictionary of hyperparameters
        mode: str, the mode of generating. Options: random, test, psychometric
        noise_on: bool, whether input noise is given

    Return:
        trial: Trial class instance, containing input and target output
    """
    # print(rule)
    config = hp
    kwargs['noise_on'] = noise_on

    seed =config['seed']
    rng = config['rng']
    trial = rule_mapping[context_name](config, mode, **kwargs)
    p_coh = trial.p_coh
    # print('p_coh',p_coh)
    cue_on = trial.epochs['cue_stimulus'][0][0]
    cue_off = trial.epochs['cue_stimulus'][1][0]
    batch_size =  kwargs['batch_size']
    n_ring_RDM = config['n_ring_RDM']
    scale_RDM = config['scale_RDM']
    #print('scale_RDM',scale_RDM)

    shuffle_matrix = []
    for i in range(cue_off-cue_on):
        num = np.arange(n_ring_RDM)
        np.random.shuffle(num)
        shuffle_matrix.append(num)
    #print(shuffle_matrix)

    x_temp = np.zeros(shape=trial.x.shape,dtype=np.float32)
    if context_name=='RDM_task':
        trial.add_angle_noise_vis(on=cue_on,off=cue_off,scale=config['scale_random']*scale_RDM,p_coh=p_coh)
        for batch_idx in range(batch_size):#config['batch_size_train']
            x_temp_1 = [trial.x[i_col,batch_idx,shuffle_matrix[i_col-cue_on]] for i_col in range(cue_on,cue_off)]
            x_temp[cue_on:cue_off,batch_idx,0:n_ring_RDM] = x_temp_1
            for i in range(-6,0,1):
                x_temp[:,batch_idx,i] = trial.x[:,batch_idx,i]
        trial.x = x_temp
        #################### sparsity ####################
        for batch_idx in range(batch_size):
            idxs = np.arange(cue_on,cue_off)
            np.random.shuffle(idxs)
            num_zero = int(config['sparsity_RDM']*(cue_off-cue_on))
            idx_zero=idxs[0:num_zero]
            trial.x[idx_zero,batch_idx,0:n_ring_RDM]=0

    if noise_on:
        trial.add_x_noise()
    if config['zero_input']=='yes':
        trial.x = np.zeros_like(trial.x)
        # print(trial.x.shape)
    # print('@@@@@HL_task trial.x',trial.x[:,:,:].shape,'\n', np.around(trial.x[0:,0,-3],decimals=2))



    return trial


# test the generation of trials
if __name__ == "__main__":
    import seaborn as sns
    from matplotlib import pyplot as plt

    import default

    print(sys.argv)
    print(len(sys.argv))

    min_interval = 100
    max_interval = 500
    num_interval = 3


    for rule_name in np.array(['RDM_task']):#,'HL_task'
        print('********* rule_name:',rule_name)
        hp = default.get_default_hp(rule_name)
        trial = generate_trials(rule_name, hp, 'random_validate', batch_size=3, noise_on=False)
        if rule_name == 'RDM_task':

            print('@@@@@ trial.x',trial.x[:,0,:].shape,'\n', np.around(trial.x[2:42,0,:],decimals=2))
            #print('@@@@@ trial.y',trial.y[:,0,:].shape,'\n', np.around(trial.y[:,0,:],decimals=2))

            # print('@@@@@ trial.x',trial.x[:,0,:].shape,'\n', np.around(trial.x[20:,1,:],decimals=2))
            # print('@@@@@ trial.y',trial.y[:,0,:].shape,'\n', np.around(trial.y[:,1,:],decimals=2))

            # print('@@@@@ trial.x',trial.x[:,0,:].shape,'\n', np.around(trial.x[20:60,2,:],decimals=2))
            # print('@@@@@ trial.y',trial.y[:,0,:].shape,'\n', np.around(trial.y[65:80,2,:],decimals=2))


        elif rule_name == 'HL_task':

            print('@@@@@HL_task trial.x',trial.x[:,0,:].shape,'\n', np.around(trial.x[20:,0,:2],decimals=2))
            print('@@@@@HL_task trial.y',trial.y[:,0,:].shape,'\n', np.around(trial.y[:,0,:2],decimals=2))

            print('@@@@@HL_task trial.x',trial.x[:,0,:].shape,'\n', np.around(trial.x[20:,1,:2],decimals=2))
            print('@@@@@HL_task trial.y',trial.y[:,0,:].shape,'\n', np.around(trial.y[:,1,:2],decimals=2))

            # print('@@@@@ trial.x',trial.x[:,0,:].shape,'\n', np.around(trial.x[20:60,2,:],decimals=2))
            # print('@@@@@ trial.y',trial.y[:,0,:].shape,'\n', np.around(trial.y[65:80,2,:],decimals=2))
