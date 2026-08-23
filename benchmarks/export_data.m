function export_data(outdir)
%EXPORT_DATA  Write every benchmark input once, from the reference toolbox's
%   own generators, as raw little-endian float64 plus a JSON header.
%
%   Every leg of the benchmark reads these files, so no leg can be measured on
%   data another leg did not see. MATLAB stores column-major and the header
%   records the shape, so a reader reconstructs the exact matrix.
%
%   Usage: export_data('/path/to/benchmarks/data')

if nargin < 1
    outdir = fullfile(fileparts(mfilename('fullpath')), 'data');
end
if ~exist(outdir, 'dir'), mkdir(outdir); end

addpath('/home/alejandrosotofranco/maggioni-toolbox/harness');

% --- diffusion operators, from MakeCircleDiffusion -----------------------
mtb_setup('DW');
for n = [256 512 1024 2048]
    T = full(double(MakeCircleDiffusion(n)));
    write_mat(fullfile(outdir, sprintf('circle_%d', n)), T, ...
              sprintf('MakeCircleDiffusion(%d), densified, double', n));
    fprintf('circle %d: %d x %d\n', n, size(T,1), size(T,2));
end

% --- point clouds, from GenerateData_and_SetParameters -------------------
mtb_setup('GMRA');
for N = [1000 2000 4000 8000 16000]
    rng(0);
    [X, ~, ~, ~] = GenerateData_and_SetParameters('D-Sphere', N, 4);
    X = double(X);                       % their driver casts to single; we do not
    write_mat(fullfile(outdir, sprintf('dsphere_%d', N)), X, ...
              sprintf('D-Sphere N=%d d=4, double, seed 0', N));
    fprintf('dsphere %d: %d x %d\n', N, size(X,1), size(X,2));
end

fprintf('\nexported to %s\n', outdir);
end

function write_mat(stem, A, note)
% Raw float64, MATLAB's own column-major order, plus a JSON header.
fid = fopen([stem '.bin'], 'w');
fwrite(fid, A, 'float64');
fclose(fid);
fid = fopen([stem '.json'], 'w');
fprintf(fid, '{"rows": %d, "cols": %d, "order": "F", "dtype": "float64", "note": "%s"}\n', ...
        size(A,1), size(A,2), note);
fclose(fid);
end
