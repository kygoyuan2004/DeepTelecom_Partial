function files = run_rfgpt_lte_four_waveforms(output_root)
%RUN_RFGPT_LTE_FOUR_WAVEFORMS Produce four independent RF-GPT UL_RMC recordings.
% The generator writes four separate MATLAB MAT files and checks every pair
% for non-proportional complex IQ samples before returning.

if nargin < 1
    output_root = [];
end
expected = fullfile(fileparts(mfilename('fullpath')), 'run_rfgpt_lte_waveform.m');
if ~strcmp(which('run_rfgpt_lte_waveform'), expected)
    error('DeepTelecom:ShadowedWrapper', 'The companion wrapper must resolve from this folder.');
end
files = run_rfgpt_lte_waveform(output_root, 4);
end
