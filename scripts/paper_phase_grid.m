% Recompute the numerical state map over the parameter range in Appendix 1,
% table 2 of the Version of Record. Run from an isolated output directory.
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here,'..','author'));
alpha_values = 0.05:0.001:0.16;
m_values = 0.9:0.01:1.8;
frequencies = zeros(length(m_values), length(alpha_values));
states = zeros(size(frequencies));
for ia = 1:length(alpha_values)
    parfor im = 1:length(m_values)
        [frequencies(im,ia),states(im,ia)] = omega_simulate(alpha_values(ia),m_values(im));
    end
end
save('phase-grid-vor.mat','alpha_values','m_values','frequencies','states');
figure('visible','off');
h = imagesc(alpha_values,m_values,frequencies);
set(gca,'YDir','normal'); set(h,'AlphaData',states==3);
xlabel('Input strength'); ylabel('Adaptation strength'); colorbar;
print('phase-grid-vor.png','-dpng','-r200');
