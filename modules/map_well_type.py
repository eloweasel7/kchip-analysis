import matplotlib.pyplot as plt

def map_well_type(wells, frame_size):
    """ Display visual map of well loading success.
    Args:
        wells (DataFrame): well locations, sizes, and labels.
        frame_size (int): size of frames, in pixels.
    """
    fig,ax = plt.subplots(figsize = (10,10))
    colors = ['green', 'red', 'yellow', 'blue']
    labels = ['good', 'single', 'triple', 'bubble']
    for well in wells.itertuples():
        color = colors[well[5]]
        label = labels[well[5]]
        rect = plt.Rectangle((well.X + (well.IndexX-1)*frame_size, well.Y + (well.IndexY-1)*frame_size), well.Width, well.Height, color = color, label = label)
        ax.add_patch(rect)

    ax.set_xlim(12000)
    ax.set_ylim(12000)
    ax.invert_xaxis()

    #setting colors for legend
    patches = []
    for i in range(len(labels)):
        p = plt.Rectangle((0,0),1,1, color = colors[i], label = labels[i])
        patches.append(p)
    ax.legend(handles = patches)
    plt.show()
