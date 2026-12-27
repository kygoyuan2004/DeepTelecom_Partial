function files = run_rfgpt_lte_two_waveforms(output_root)
%RUN_RFGPT_LTE_TWO_WAVEFORMS Produce two RF-GPT UL_RMC recordings.
% Adapted from kygoyuan2004/DeepTelecom_Partial, Apache-2.0,
% af1c173fb434a759eab0b4e1be703936e9784935, scripts/run_rfgpt_lte_two_waveforms.m.
% Changes: use the shared checked implementation and return the verified paths.
% Example: addpath('scripts'); run_rfgpt_lte_two_waveforms('outputs/new-pair');

if nargin < 1
    output_root = [];
end
expected = fullfile(fileparts(mfilename('fullpath')), 'run_rfgpt_lte_waveform.m');
if ~strcmp(which('run_rfgpt_lte_waveform'), expected)
    error('DeepTelecom:ShadowedWrapper', 'The companion wrapper must resolve from this folder.');
end
files = run_rfgpt_lte_waveform(output_root, 2);
end
