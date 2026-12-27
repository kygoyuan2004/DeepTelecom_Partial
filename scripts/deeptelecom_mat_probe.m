function [files, rho] = deeptelecom_mat_probe(output_root)
%DEEPTELECOM_MAT_PROBE Generate a deterministic, base-MATLAB OFDM control.
% Generic QPSK-OFDM. No RF-GPT, LTE Toolbox, LTE conformance, channel or noise.
% Example: addpath('scripts'); deeptelecom_mat_probe('outputs/ofdm-probe');

if nargin < 1 || isempty(output_root)
    output_root = fullfile(fileparts(fileparts(mfilename('fullpath'))), ...
        'outputs', 'v03', 'waveform-matlab', 'base-matlab');
end
if ~(ischar(output_root) && isrow(output_root) || ...
        isstring(output_root) && isscalar(output_root) && ~ismissing(output_root))
    error('DeepTelecom:InvalidOutput', 'Specify a single new output directory.');
end
output_root = char(output_root);
if isempty(strtrim(output_root)) || isfolder(output_root) || isfile(output_root)
    error('DeepTelecom:InvalidOutput', 'A new, unused output directory is required.');
end
[ok, ~, id] = mkdir(output_root);
if ~ok || ~isempty(id)
    error('DeepTelecom:InvalidOutput', 'Could not reserve a new output directory.');
end

Fs = 3840000;
nfft = 256;
active_bins = [-90:-1, 1:90].';
cp_lengths = repmat([20; 18; 18; 18; 18; 18; 18], 20, 1);
technology = 'OFDM-QPSK';
producer = 'DeepTelecom/base-MATLAB-OFDM-v1';
bins = mod(active_bins, nfft) + 1;
K = numel(active_bins);
M = numel(cp_lengths);
N = M * nfft + sum(cp_lengths);
seeds = [42, 43];
files = cell(1, 2);
signals = complex(zeros(N, 2));
for k = 1:2
    seed = seeds(k);
    stream = RandStream('mt19937ar', 'Seed', seed);
    signs = 2 * (rand(stream, 2, K * M) >= 0.5) - 1;
    points = reshape(complex(signs(1,:), signs(2,:)), K, M) / sqrt(2);
    grid = complex(zeros(nfft, M));
    grid(bins,:) = points;
    useful = ifft(grid, nfft, 1) * (nfft / sqrt(K));
    y = complex(zeros(N, 1, 'single'));
    offset = 0;
    for col = 1:M
        cp = cp_lengths(col);
        idx = offset + (1:(nfft + cp));
        y(idx) = single([useful(end-cp+1:end,col); useful(:,col)]);
        offset = offset + numel(idx);
    end
    files{k} = fullfile(output_root, sprintf('OFDM_QPSK_%06d.mat', k));
    save(files{k}, 'y', 'Fs', 'seed', 'nfft', 'active_bins', ...
        'cp_lengths', 'technology', 'producer', '-v7');
    saved = load(files{k}, 'y', 'Fs');
    assert(saved.Fs == Fs && isequal(saved.y, y), 'MAT round-trip mismatch.');
    signals(:,k) = double(saved.y);
    starts = cumsum(nfft + cp_lengths).' - nfft;
    bodies = signals(starts + (1:nfft).', k);
    bodies = reshape(bodies, nfft, M);
    recovered = fft(bodies, nfft, 1) * (sqrt(K) / nfft);
    evm = norm(recovered(bins,:) - points, 'fro') / norm(points, 'fro');
    assert(isfinite(evm) && evm < 2e-7, 'Excessive QPSK reconstruction error.');
    fprintf('Stream %d, %d samples at %.0f Hz, EVM %.12g\n', k, N, Fs, evm);
end
rho = abs(signals(:,1)' * signals(:,2)) / (norm(signals(:,1)) * norm(signals(:,2)));
assert(isfinite(rho) && rho < 0.1, 'Probe streams are too correlated.');
fprintf('Absolute normalized inner product %.12g\n', rho);
end
