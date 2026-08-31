function bench_matlab_reference(datadir, outfile)
%BENCH_MATLAB_REFERENCE  Time the reference toolbox on the exported inputs.
%
%   Reads the same .bin files every other leg reads, so no leg is measured on
%   data another leg did not see.
%
%   DWPTree.m and gsqr.m print per-level and per-column progress with no
%   verbosity switch, so every timed call is wrapped in evalc. That keeps
%   terminal I/O out of the number while leaving the sprintf formatting inside,
%   where the distributed code puts it. The cost of the printing itself is
%   measured separately below.

if nargin < 1, datadir = fullfile(fileparts(mfilename('fullpath')), 'data'); end
if nargin < 2, outfile = fullfile(fileparts(mfilename('fullpath')), 'results', 'matlab_reference.jsonl'); end

addpath('/home/alejandrosotofranco/maggioni-toolbox/harness');
fid = fopen(outfile, 'w');
maxNumCompThreads(1);   % every leg is single-threaded

% ---- diffusion wavelets, matched against vitali's defaults ---------------
mtb_setup('DW');
opts = struct('Wavelets', true, 'ExtendBases', 1, 'OpThreshold', 0, 'StopFcns', 1);
% N = 2048 runs once: it takes about four minutes and the fourth point is
% what decides whether the reference's exponent is really below three.
for n = [256 512 1024 2048]
    T = read_matrix(fullfile(datadir, sprintf('circle_%d', n)));
    s = evalc('DWPTree(T, 2, 1e-8, opts);'); %#ok<NASGU>   % warm-up, untimed

    reps = 3; if n >= 1024, reps = 1; end
    times = zeros(1, reps);
    for r = 1:reps
        t = tic;
        s = evalc('Tree = DWPTree(T, 10, 1e-8, opts);'); %#ok<NASGU>
        times(r) = toc(t);
    end
    dims = zeros(1, size(Tree,1));
    for j = 1:size(Tree,1)
        if isempty(Tree{j,1}) || ~isfield(Tree{j,1}, 'ExtBasis'), dims(j) = 0; continue; end
        dims(j) = size(Tree{j,1}.ExtBasis, 2);
    end
    emit(fid, 'matlab_reference', 'diffusion_wavelets', n, times, mat2str(dims));
    fprintf('DW  ref N=%5d  %8.3f s\n', n, median(times));
end

% ---- the cost of the progress printing ----------------------------------
T = read_matrix(fullfile(datadir, 'circle_512'));
t = tic; s = evalc('Tree = DWPTree(T, 10, 1e-8, opts);'); quiet = toc(t); %#ok<NASGU>
t = tic;          Tree = DWPTree(T, 10, 1e-8, opts);      loud  = toc(t);
emit(fid, 'matlab_reference', 'dwptree_printing_overhead', 512, [quiet loud], ...
     sprintf('evalc %.3f s, unsuppressed %.3f s', quiet, loud));
fprintf('printing: evalc %.3f s against unsuppressed %.3f s\n', quiet, loud);

% ---- GMRA ---------------------------------------------------------------
mtb_setup('GMRA');
for N = [1000 2000 4000 8000 16000]
    X = read_matrix(fullfile(datadir, sprintf('dsphere_%d', N)));
    rng(0);
    [Xgen, GMRAopts, ~, ~] = GenerateData_and_SetParameters('D-Sphere', N, 4);
    drift = max(max(abs(double(Xgen) - X)));
    GMRAopts.ManifoldDimension = 4;
    s = evalc('GMRA(X, GMRAopts);'); %#ok<NASGU>            % warm-up, untimed

    times = zeros(1, 11);
    for r = 1:11
        t = tic;
        s = evalc('gMRA = GMRA(X, GMRAopts);'); %#ok<NASGU>
        times(r) = toc(t);
    end
    note = sprintf('nodes=%d drift=%.1e', numel(gMRA.cp), drift);
    emit(fid, 'matlab_reference', 'gmra', N, times, note);
    fprintf('GMRA ref N=%6d  %8.3f s  (%s)\n', N, median(times), note);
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
