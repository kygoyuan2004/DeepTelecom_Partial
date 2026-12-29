function files = run_rfgpt_lte_waveform(output_root, count)
%RUN_RFGPT_LTE_WAVEFORM Produce one RF-GPT UL_RMC recording by default.
% Adapted from kygoyuan2004/DeepTelecom_Partial, Apache-2.0,
% af1c173fb434a759eab0b4e1be703936e9784935, scripts/run_rfgpt_lte_waveform.m.
% Changes: shared checked serial generation, scoped path/RNG, new outputs only.
% Example: addpath('scripts'); run_rfgpt_lte_waveform('outputs/new-lte');
% DEEPTELECOM_RFGPT_ROOT must refer to a trusted, locally reviewed checkout.

if nargin < 2
    count = 1;
end
validateattributes(count, {'double'}, {'scalar','integer','>=',1,'<=',4});
if nargin < 1 || isempty(output_root)
    labels = {'lte-single','lte-pair','lte-triple','lte-four'};
    output_root = fullfile(fileparts(fileparts(mfilename('fullpath'))), ...
        'outputs', 'v03', 'waveform-matlab', labels{count});
end
if ~(ischar(output_root) && isrow(output_root) || ...
        isstring(output_root) && isscalar(output_root) && ~ismissing(output_root))
    error('DeepTelecom:InvalidOutput', 'Specify a single new output directory.');
end
output_root = char(output_root);
if isempty(strtrim(output_root)) || isfolder(output_root) || isfile(output_root)
    error('DeepTelecom:InvalidOutput', 'A new, unused output directory is required.');
end
root = getenv('DEEPTELECOM_RFGPT_ROOT');
if isempty(root)
    error('DeepTelecom:MissingRFGPT', ...
        'Set DEEPTELECOM_RFGPT_ROOT to the trusted RF-GPT checkout.');
end
generators = fullfile(root, 'MATLAB_WaveGen_202608', 'generators');
if ~isfolder(generators) || contains(generators, pathsep)
    error('DeepTelecom:MissingRFGPT', 'The selected RF-GPT generator folder is unavailable.');
end
sources = dir(fullfile(generators, '**', 'lte_generator.m'));
if numel(sources) ~= 1 || sources.isdir
    error('DeepTelecom:MissingRFGPT', 'Expected exactly one lte_generator.m.');
end
if isempty(ver('lte')) || isempty(which('lteRMCULTool'))
    error('DeepTelecom:MissingLTE', 'The LTE Toolbox uplink RMC generator is unavailable.');
end
old_path = path;
old_rng = rng;
restore_path = onCleanup(@() path(old_path));
restore_rng = onCleanup(@() rng(old_rng));
addpath(genpath(generators), '-end');
selected = fullfile(sources.folder, sources.name);
if ~strcmp(which('lte_generator'), selected)
    error('DeepTelecom:ShadowedGenerator', 'The resolved LTE generator is not the selected file.');
end
[ok, ~, id] = mkdir(output_root);
if ~ok || ~isempty(id)
    error('DeepTelecom:InvalidOutput', 'Could not reserve a new output directory.');
end
counts = struct('train', count, 'val', 0, 'test', 0);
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

files = cell(1, count);
samples = cell(1, count);
for k = 1:count
    files{k} = fullfile(output_root, 'train', sprintf('LTE_UL_%06d.mat', k));
    if ~isfile(files{k})
        error('DeepTelecom:MissingWaveform', 'Expected LTE waveform %d is missing.', k);
    end
    record = load(files{k}, 'y', 'Fs');
    if ~isfield(record,'y') || ~isfield(record,'Fs') || ...
            ~isequal(double(record.Fs),3840000) || ...
            ~(isa(record.y,'single') || isa(record.y,'double')) || ...
            ~isvector(record.y) || numel(record.y) ~= 38400 || ...
            isreal(record.y) || any(~isfinite(record.y(:))) || norm(record.y(:)) == 0
        error('DeepTelecom:InvalidWaveform', 'Expected 10 ms of finite complex IQ at 3.84 MHz.');
    end
    samples{k} = double(record.y(:));
end
if count > 1
    for a = 1:count
        for b = a + 1:count
            rho = abs(samples{a}' * samples{b}) / (norm(samples{a}) * norm(samples{b}));
            if ~isfinite(rho) || rho >= 1 - 1e-7
                error('DeepTelecom:Duplicate', ...
                    'RF-GPT outputs %d and %d are proportional or invalid.', a, b);
            end
            fprintf('Absolute normalized inner product %d/%d %.12g\n', a, b, rho);
        end
    end
end
fprintf('Validated %d RF-GPT UL_RMC recording(s) under %s\n', count, output_root);
end
