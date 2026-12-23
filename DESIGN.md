# Veriscope design rules

All styles live in `style.css`. The system is adapted from the Stripe-inspired
[DESIGN.md](https://github.com/VoltAgent/awesome-design-md/tree/main/design-md/stripe) of awesome-design-md (MIT):
light surfaces, navy text, thin outlines, unbolded headings, pill buttons and aligned figures. Stripe's own colours, font
and gradient are not used.

- **Colour:** purple `#5c0f8b` is for actions, links and the selected item only. Text is navy `#0d253d`, secondary text
  `#56657a`, page `#f6f9fc`, panels white with a `#e3e8ee` outline.
- **Meaning:** green, red and grey tags mean better, worse and no clear difference, always with a word and a symbol.
  Orange is only for the heat maps.
- **Scans** stay on black, unrounded pixels, without filters or decoration.
- **Type:** system font. Headings are large, not bold, and slightly tight; body text is 15 px.
- **Shape:** buttons and tags are pills, fields have 6 px corners, panels 12 px. One filled button per area.
- **Space:** steps of 4, 8, 12, 16, 24, 32 and 48 px.
- **Access:** text contrast at least 4.5:1, outlines of controls 3:1, touch targets 44 px, visible keyboard focus.
- **Do not add** gradients, coloured side stripes, web fonts or decorative images.
