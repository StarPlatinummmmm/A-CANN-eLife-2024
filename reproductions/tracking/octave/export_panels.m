% Run inside an isolated server-side working copy of the selected panel script.
addpath(getenv('ACANN_OCTAVE_HELPERS'));
graphics_toolkit('gnuplot');
set(0,'defaultfigurevisible','off');
set(0,'defaultaxesfontname','DejaVu Sans','defaulttextfontname','DejaVu Sans');
fftw('threads', 1);
rng(42, 'twister');
source(getenv('ACANN_PANEL_SCRIPT'));
panel_output = getenv('ACANN_PANEL_OUTPUT');
panel_vars = whos();
panel_names = {};
for i = 1:numel(panel_vars)
  if any(strcmp(panel_vars(i).class, {'double','single','logical'})) && panel_vars(i).bytes <= 8000000
    panel_names{end+1} = panel_vars(i).name;
  end
end
save('-mat7-binary', fullfile(panel_output,'panel-data.mat'), panel_names{:});
panel_figures = sort(findall(0,'type','figure'));
assert(!isempty(panel_figures));
for i = 1:numel(panel_figures)
  normalize_ticks(panel_figures(i));
  if strcmp(getenv('ACANN_EXPORT_SURFACES'),'1')
    ax = get(panel_figures(i),'currentaxes');
    s = flipud(findobj(ax,'type','surface')(:));
    l = flipud(findobj(ax,'type','line')(:));
    assert(numel(s)==2 && numel(l)==4);
    plot_data = struct();
    for k = 1:numel(s)
      for prop = {'xdata','ydata','zdata','cdata'}
        plot_data.(sprintf('s%d_%s',k,prop{1})) = get(s(k),prop{1});
      end
    end
    for k = 1:numel(l)
      for prop = {'xdata','ydata','zdata','color','linewidth','marker','markersize','linestyle'}
        plot_data.(sprintf('l%d_%s',k,prop{1})) = get(l(k),prop{1});
      end
    end
    for prop = {'xlim','ylim','zlim','view','xtick','ytick','ztick'}
      plot_data.(prop{1}) = get(ax,prop{1});
    end
    save('-mat7-binary', fullfile(panel_output,sprintf('surface-%02d.mat',i)), '-struct','plot_data');
  else
    print(panel_figures(i),fullfile(panel_output,sprintf('figure-%02d.png',i)),'-dpng','-r120');
  end
end
fprintf('EXPORTED %d figure(s) and %d numerical variables\n',numel(panel_figures),numel(panel_names));
