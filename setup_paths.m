function root = setup_paths()
%SETUP_PATHS Add all LR-ADI-FREE source and script folders to the MATLAB path.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'scripts'));
addpath(fullfile(root, 'src', 'solvers'));
addpath(fullfile(root, 'src', 'models'));
addpath(fullfile(root, 'src', 'utils'));
end
