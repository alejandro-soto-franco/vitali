function bench_matlab_vitali(mode, datadir, outfile)
%BENCH_MATLAB_VITALI  Time vitali called from MATLAB through its Python interface.
%
%   mode is "InProcess" or "OutOfProcess". pyenv cannot change mode once Python
%   has loaded, so each mode needs its own MATLAB session.
%
%   The timed region is the whole round trip a MATLAB user pays: MATLAB array
%   to numpy, the call, and the result back. That is the number that decides
%   whether the bridge is usable, so the conversions stay inside it.

if nargin < 1, mode = "OutOfProcess"; end
if nargin < 2, datadir = fullfile(fileparts(mfilename('fullpath')), 'data'); end
if nargin < 3, outfile = fullfile(fileparts(mfilename('fullpath')), 'results', ...
                                  sprintf('matlab_vitali_%s.jsonl', lower(mode))); end

pyenv(Version = "/home/venvs/vitali-bench/bin/python", ExecutionMode = mode);
addpath('/home/alejandrosotofranco/vitali/matlab');
maxNumCompThreads(1);

leg = sprintf('matlab_vitali_%s', lower(mode));
fid = fopen(outfile, 'w');
vit = py.importlib.import_module('vitali');
fprintf('vitali %s through MATLAB, %s\n', string(py.getattr(vit, '__version__')), mode);

% ---- diffusion wavelets --------------------------------------------------
for n = [256 512 1024]
    T = read_matrix(fullfile(datadir, sprintf('circle_%d', n)));
    warm = py.vitali.diffusion_wavelets(tonumpy(T), pyargs('levels', int64(2))); %#ok<NASGU>
    reps = 3; if n >= 1024, reps = 1; end
    times = zeros(1, reps);
    for r = 1:reps
        t = tic;
        tree = py.vitali.diffusion_wavelets(tonumpy(T), ...
                   pyargs('levels', int64(10), 'precision', 1e-8, ...
                          'op_threshold', 0.0, 'stop_fcns', int64(1), 'wavelets', true));
        dims = double(py.array.array('d', tree.scaling_dimensions()));
        times(r) = toc(t);
    end
    emit(fid, leg, 'diffusion_wavelets', n, times, mat2str(dims));
    fprintf('DW  %s N=%5d  %8.3f s\n', mode, n, median(times));
end

% ---- per-call overhead ---------------------------------------------------
Xs = read_matrix(fullfile(datadir, 'dsphere_1000')).';
warm = py.vitali.gmra(tonumpy(Xs), pyargs('min_leaf_size', int64(50))); %#ok<NASGU>
probe = zeros(1, 200);
for r = 1:200
    t = tic;
    tr = py.vitali.gmra(tonumpy(Xs), pyargs('min_leaf_size', int64(50), ...
                                            'manifold_dimension', int64(4)));
    nd = double(tr.num_nodes); %#ok<NASGU>
    probe(r) = toc(t);
end
emit(fid, leg, 'overhead_probe', 1000, probe, 'gmra on 1000 points');
fprintf('overhead probe %s: median %.4f s\n', mode, median(probe));

% ---- GMRA ----------------------------------------------------------------
for N = [1000 2000 4000 8000 16000]
    X = read_matrix(fullfile(datadir, sprintf('dsphere_%d', N))).';   % n_points x n_features
    warm = py.vitali.gmra(tonumpy(X), pyargs('min_leaf_size', int64(50))); %#ok<NASGU>
    times = zeros(1, 11);
    for r = 1:11
        t = tic;
        tree = py.vitali.gmra(tonumpy(X), pyargs('min_leaf_size', int64(50), ...
                                                 'manifold_dimension', int64(4)));
        nodes = double(tree.num_nodes);
        times(r) = toc(t);
    end
    emit(fid, leg, 'gmra', N, times, sprintf('nodes=%d', nodes));
    fprintf('GMRA %s N=%6d  %8.3f s  nodes=%d\n', mode, N, median(times), nodes);
end

fclose(fid);
fprintf('\nwrote %s\n', outfile);
end

function A = read_matrix(stem)
h = fileread([stem '.json']);
rows = sscanf(h(strfind(h, '"rows"') + 7 : end), '%*[: ]%d');
cols = sscanf(h(strfind(h, '"cols"') + 7 : end), '%*[: ]%d');
fid = fopen([stem '.bin'], 'r');
v = fread(fid, rows * cols, 'float64');
fclose(fid);
A = reshape(v, rows, cols);
end

function emit(fid, leg, kase, n, times, check)
fprintf(fid, '{"leg":"%s","case":"%s","n":%d,"reps":%d,"median_s":%.6f,"min_s":%.6f,"times":[%s],"check":"%s"}\n', ...
        leg, kase, n, numel(times), median(times), min(times), ...
        strjoin(arrayfun(@(x) sprintf('%.6f', x), times, 'UniformOutput', false), ', '), check);
end
