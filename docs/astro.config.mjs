// @ts-check
// The shared max-models docs setup (@max-models/maxpages): served at
// https://max-models.github.io/plasma-data/, with math, the API reference and a link check.
import { defineDocs } from '@max-models/maxpages';

export default defineDocs({
	repo: 'plasma-data',
	title: 'plasma-data',
	description: 'The output format and field maps shared by the max-models codes.',
	pythonPackage: 'plasma_data',
	nav: [
		{ label: 'Getting started', link: '/getting-started/installation/' },
		{ label: 'Examples', link: '/examples/' },
		{ label: 'Development', link: '/development/docs/' },
		{ label: 'API', link: '/api/plasma_data/' },
	],
	sidebar: [
		{
			label: 'Getting started',
			items: [
				{ label: 'Installation', slug: 'getting-started/installation' },
				{ label: 'Quickstart', slug: 'getting-started/quickstart' },
			],
		},
		{
			label: 'Examples',
			items: [
				{ autogenerate: { directory: 'examples' } },
				{ label: 'Scripts', items: [{ autogenerate: { directory: 'example-scripts' } }] },
			],
		},
		{
			label: 'Development',
			items: [
				{ label: 'Building the docs', slug: 'development/docs' },
				{ label: 'Publishing', slug: 'development/publishing' },
			],
		},
	],
});
