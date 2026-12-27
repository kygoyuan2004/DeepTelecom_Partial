function run_rfgpt_lte_waveform(output_root)
%RUN_RFGPT_LTE_WAVEFORM Generate one RFGPT LTE waveform for signal_channel.
%
% This wrapper is intentionally dormant until a licensed MATLAB installation
% is available. It calls the existing RFGPT LTE generator and asks it to save
% the time-domain y/Fs artifact instead of a spectrogram image.
%
% Example from the DeepTelecom repository root
%   matlab -batch "run('scripts/run_rfgpt_lte_waveform.m')"
% For a custom destination, call the function from MATLAB with one argument.

if nargin < 1 || isempty(output_root)
    output_root = fullfile(pwd, 'artifacts', 'rfgpt_lte_matlab_smoke');
end
output_root = char(string(output_root));

rfgpt_root = getenv('DEEPTELECOM_RFGPT_ROOT');
if isempty(rfgpt_root)
    error('Set DEEPTELECOM_RFGPT_ROOT to the RFGPT checkout before running MATLAB.');
end
rfgpt_generators = fullfile(rfgpt_root, 'MATLAB_WaveGen_202608', 'generators');
if ~isfolder(rfgpt_generators)
    error('RFGPT generator directory not found: %s', rfgpt_generators);
end
addpath(genpath(rfgpt_generators));

counts = struct('train', 1, 'val', 0, 'test', 0);
lte_generator( ...
    'root', output_root, ...
    'counts', counts, ...
    'imgSize', [64 64], ...
    'waveformTypes', {'UL_RMC'}, ...
    'maxUsers', 1, ...
    'typeWeights', 1, ...
    'bandwidths', {'3MHz'}, ...
    'snrRange', [20 20.1], ...
    'save_waveform_only', true, ...
    'save_waveforms', false, ...
    'useParallel', false, ...
    'debug', false, ...
    'seed', 42);

fprintf('RFGPT LTE waveform written under %s\n', output_root);
end
