function normalize_ticks(fig)
  % Empty entries in MATLAB label cells render as blank ticks.
  axes_handles = findall(fig,'type','axes');
  for ax = axes_handles'
    for name = {'xticklabel','yticklabel','zticklabel'}
      k = name{1}; labels = get(ax,k);
      if iscell(labels) && ~iscellstr(labels)
        for j = 1:numel(labels)
          if isempty(labels{j}), labels{j} = '';
          elseif isnumeric(labels{j}), labels{j} = num2str(labels{j}); end
        end
        set(ax,k,labels);
      end
    end
  end
end
